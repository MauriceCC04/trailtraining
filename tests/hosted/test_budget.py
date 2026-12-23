"""The AI client that can't overspend, and the settings and keys around it. No database."""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from openai import APIConnectionError, APIStatusError
from starlette.requests import Request
from trailtraining.hosted.app import client_address
from trailtraining.hosted.budget import BudgetedClient, OverBudget
from trailtraining.hosted.security import KeyRing, new_encryption_key
from trailtraining.hosted.settings import HostedSettings
from trailtraining.util.errors import ConfigError


class Inner:
    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []
        self.responses = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _reply(**usage: Any) -> Any:
    return SimpleNamespace(usage=usage or None)


def _client(inner: Inner, limit: str = "1", reports: Any = None) -> BudgetedClient:
    return BudgetedClient(
        inner,
        limit_usd=Decimal(limit),
        input_usd_per_mtok=Decimal(1),
        output_usd_per_mtok=Decimal(10),
        zero_retention=True,
        report=lambda *r: reports.append(r) if reports is not None else None,
        sleep=lambda _s: None,
    )


def _status_error(status: int) -> APIStatusError:
    err = APIStatusError.__new__(APIStatusError)  # its constructor needs a full HTTP response
    err.status_code = status
    return err


def test_uses_the_reported_cost_or_works_it_out() -> None:
    inner = Inner(_reply(cost=0.25), _reply(input_tokens=1000, output_tokens=100))
    client = _client(inner)
    client.create(input="a")
    assert client.spent == Decimal("0.25")
    client.create(input="a")
    assert client.spent == Decimal("0.252")
    assert inner.calls[0]["extra_body"]["provider"] == {"data_collection": "deny", "zdr": True}


def test_shortens_or_refuses_a_call_that_does_not_fit() -> None:
    inner = Inner(_reply(cost=0.06), _reply(cost=0.01))
    client = _client(inner, "0.10")
    client.create(input="a", max_output_tokens=50_000)
    tokens = inner.calls[0]["max_output_tokens"]
    assert 9_000 < tokens < 10_000  # what $0.10 can pay for
    with pytest.raises(OverBudget):
        client.create(input="é" * 30_000)  # 60,000 bytes: $0.06 for the input alone
    assert len(inner.calls) == 1


def test_errors_are_charged_only_when_the_call_may_be_billed() -> None:
    request: Any = SimpleNamespace(headers={})
    refused = _client(Inner(_status_error(400)))
    with pytest.raises(APIStatusError):
        refused.create(input="a")
    assert refused.spent == 0

    lost = _client(Inner(APIConnectionError(request=request)))
    with pytest.raises(APIConnectionError):
        lost.create(input="a")
    assert lost.spent > Decimal("0.2")

    busy = Inner(_status_error(429), _status_error(503), _reply(cost=0.01))
    client = _client(busy)
    client.create(input="a")
    assert len(busy.calls) == 3 and client.spent == Decimal("0.01")


def test_a_stream_cut_short_is_charged_in_full() -> None:
    def events(finish: bool) -> Iterator[Any]:
        yield {"type": "response.output_text.delta", "delta": "Hi"}
        if finish:
            yield {"type": "response.completed", "response": {"usage": {"cost": 0.01}}}

    reports: list[tuple[Decimal, Decimal]] = []
    client = _client(Inner(events(True), events(False)), reports=reports)
    assert len(list(client.create(input="a", stream=True))) == 2
    assert client.spent == Decimal("0.01")
    list(client.create(input="a", stream=True))
    at_risk = reports[2][1]
    assert at_risk > 0 and client.spent == Decimal("0.01") + at_risk


def test_key_ring() -> None:
    first, second = new_encryption_key("a"), new_encryption_key("b")
    blob = KeyRing(first).encrypt("secret", context="u1")
    assert blob != KeyRing(first).encrypt("secret", context="u1")
    assert KeyRing(f"{second},{first}").decrypt(blob, context="u1") == "secret"
    for ring, context in ((KeyRing(first), "u2"), (KeyRing(second), "u1")):
        with pytest.raises(ConfigError):
            ring.decrypt(blob, context=context)
    for bad in ("", "a:short", "nokey", f"{first},{first}"):
        with pytest.raises(ConfigError):
            KeyRing(bad)


def test_settings_refuse_an_unsafe_address_and_hide_secrets() -> None:
    env = {
        "DATABASE_URL": "postgresql://u:db-password@h/d",
        "ENCRYPTION_KEYS": "k",
        "PUBLIC_URL": "http://example.com",
        "OPERATOR_NAME": "Me",
        "CONTACT_EMAIL": "me@example.com",
        "OPENROUTER_API_KEY": "sk-secret",
    }
    with pytest.raises(ConfigError, match="https"):
        HostedSettings.from_env(env)
    settings = HostedSettings.from_env({**env, "PUBLIC_URL": "https://example.com/"})
    assert settings.origin == "https://example.com" and settings.secure
    assert "secret" not in repr(settings).replace("client_secret", "")
    assert "db-password" not in repr(settings)
    with pytest.raises(ConfigError):
        HostedSettings.from_env({**env, "PUBLIC_URL": "https://a.b", "APP_MONTHLY_USD": "lots"})


def test_a_made_up_forwarded_address_is_not_trusted() -> None:
    scope = {
        "type": "http",
        "headers": [(b"x-forwarded-for", b"1.1.1.1, 2.2.2.2")],
        "client": ("9.9.9.9", 1),
    }
    assert client_address(Request(scope), 0) == "9.9.9.9"
    assert client_address(Request(scope), 1) == "2.2.2.2"
