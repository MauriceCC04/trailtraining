from __future__ import annotations

import socket
import stat
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import requests
from trailtraining.util.errors import ConfigError, ExternalServiceError
from trailtraining.web.auth_server import AuthCallbackServer


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _get(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as err:
        return int(err.code)


def _hit_later(url: str, delay: float = 0.2) -> None:
    threading.Timer(delay, lambda: _get(url)).start()


def test_server_returns_code_and_checks_state() -> None:
    port = _free_port()
    base = f"http://127.0.0.1:{port}/authorization"
    with AuthCallbackServer("127.0.0.1", port, "/authorization", expected_state="abc") as srv:
        # Wrong state and wrong path are ignored; the real callback is accepted.
        assert _get(f"{base}?code=evil&state=other") == 400
        assert _get(f"http://127.0.0.1:{port}/elsewhere?code=x&state=abc") == 404
        _hit_later(f"{base}?code=good&state=abc")
        assert srv.wait_for_code(timeout=5) == "good"


def test_server_reports_denied_authorization_immediately() -> None:
    port = _free_port()
    with AuthCallbackServer("127.0.0.1", port, "/authorization", expected_state="s") as srv:
        _hit_later(f"http://127.0.0.1:{port}/authorization?error=access_denied&state=s")
        started = time.monotonic()
        with pytest.raises(ExternalServiceError, match="access_denied"):
            srv.wait_for_code(timeout=30)
        assert time.monotonic() - started < 5


def test_server_fails_fast_when_port_is_taken() -> None:
    with socket.socket() as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen()
        port = int(blocker.getsockname()[1])

        srv = AuthCallbackServer("127.0.0.1", port, "/authorization")
        with pytest.raises(ConfigError) as exc:
            srv.start()
        assert "already in use" in (exc.value.hint or "")
        assert "STRAVA_REDIRECT_URI" in (exc.value.hint or "")


def test_server_times_out_with_hint() -> None:
    port = _free_port()
    with (
        AuthCallbackServer("127.0.0.1", port, "/cb") as srv,
        pytest.raises(ExternalServiceError, match="Timed out"),
    ):
        srv.wait_for_code(timeout=0.3)


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("http://127.0.0.1:5000/authorization", ("127.0.0.1", 5000, "/authorization")),
        ("http://localhost:8765/cb", ("localhost", 8765, "/cb")),
        ("http://127.0.0.1/", ("127.0.0.1", 80, "/")),
    ],
)
def test_redirect_listen_address(uri: str, expected: tuple[str, int, str]) -> None:
    from trailtraining.pipelines.strava import _redirect_listen_address

    assert _redirect_listen_address(uri) == expected


@pytest.mark.parametrize("uri", ["https://example.com/cb", "https://127.0.0.1:5000/cb"])
def test_redirect_listen_address_rejects_non_local(uri: str) -> None:
    from trailtraining.pipelines.strava import _redirect_listen_address

    with pytest.raises(ConfigError):
        _redirect_listen_address(uri)


def test_interactive_authorize_uses_port_from_redirect_uri(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import trailtraining.pipelines.strava as strava_mod
    from trailtraining.data.strava import StravaOAuthConfig

    port = _free_port()
    cfg = StravaOAuthConfig("1", "secret", f"http://127.0.0.1:{port}/cb")

    def fake_open(url: str) -> bool:
        state = url.split("state=")[1].split("&")[0]
        _hit_later(f"http://127.0.0.1:{port}/cb?code=the-code&state={state}")
        return True

    exchanged: dict[str, Any] = {}

    def fake_exchange(config: Any, code: str) -> dict[str, Any]:
        exchanged["code"] = code
        return {"access_token": "a", "refresh_token": "r", "expires_at": time.time() + 3600}

    monkeypatch.setattr(strava_mod.webbrowser, "open", fake_open)
    monkeypatch.setattr(strava_mod, "exchange_code_for_token", fake_exchange)

    token_path = tmp_path / "strava_token.json"
    token = strava_mod._interactive_authorize(cfg, token_path)

    assert exchanged["code"] == "the-code"
    assert token["access_token"] == "a"
    assert token_path.exists()


def test_redirect_uri_defaults_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining.data.strava import DEFAULT_REDIRECT_URI, StravaOAuthConfig

    monkeypatch.setenv("STRAVA_CLIENT_ID", "1")
    monkeypatch.setenv("STRAVA_CLIENT_SECRET", "s")
    monkeypatch.delenv("STRAVA_REDIRECT_URI", raising=False)

    assert StravaOAuthConfig.from_env().redirect_uri == DEFAULT_REDIRECT_URI


def test_missing_client_id_is_config_error_with_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining.data.strava import StravaOAuthConfig

    monkeypatch.delenv("STRAVA_CLIENT_ID", raising=False)
    monkeypatch.setenv("TRAILTRAINING_PROFILE", "me")

    with pytest.raises(ConfigError) as exc:
        StravaOAuthConfig.from_env()
    assert "me/settings.env" in (exc.value.hint or "")
    assert "config set STRAVA_CLIENT_ID" in (exc.value.hint or "")


def test_revoked_refresh_token_triggers_new_sign_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import trailtraining.data.strava as ds

    token_path = tmp_path / "t.json"
    ds.save_token({"access_token": "old", "refresh_token": "r", "expires_at": 0}, token_path)

    def fake_refresh(config: Any, refresh_token: str) -> dict[str, Any]:
        resp = requests.Response()
        resp.status_code = 401
        raise requests.HTTPError(response=resp)

    monkeypatch.setattr(ds, "refresh_access_token", fake_refresh)
    cfg = ds.StravaOAuthConfig("1", "s", ds.DEFAULT_REDIRECT_URI)

    assert ds.get_valid_token(cfg, token_path) is None


def test_saved_token_is_private(tmp_path: Path) -> None:
    import trailtraining.data.strava as ds

    path = ds.save_token({"access_token": "x"}, tmp_path / "t.json")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
