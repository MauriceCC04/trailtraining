"""An AI client that can't spend more than it was given.

Before each call it works out the most that call could cost, and refuses when that doesn't
fit in what is left. The estimate counts one token per byte sent, which text never exceeds.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from decimal import Decimal
from typing import Any

from openai import APIConnectionError, APIStatusError

from trailtraining.llm.usage import _get, _num
from trailtraining.util.errors import TrailTrainingError

DEFAULT_OUTPUT_TOKENS = 24_000
MIN_OUTPUT_TOKENS = 3_000
_MILLION = Decimal(1_000_000)
_LAST_EVENTS = ("response.completed", "response.incomplete", "response.failed")
_RETRY_WAITS = (2, 6)  # seconds; only after errors that aren't billed


class OverBudget(TrailTrainingError):
    pass


class BudgetedClient:
    """Stands in for the OpenAI client: only `client.responses.create(...)` is used."""

    def __init__(
        self,
        inner: Any,
        *,
        limit_usd: Decimal,
        input_usd_per_mtok: Decimal,
        output_usd_per_mtok: Decimal,
        zero_retention: bool,
        report: Callable[[Decimal, Decimal], None],
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._inner = inner
        self._limit = limit_usd
        self._in = input_usd_per_mtok / _MILLION
        self._out = output_usd_per_mtok / _MILLION
        self._routing = {"data_collection": "deny", **({"zdr": True} if zero_retention else {})}
        self._report = report  # (spent so far, what the running call could still add)
        self._sleep = sleep
        self.spent = Decimal(0)
        self.responses = self

    def _affordable(self, kwargs: dict[str, Any]) -> tuple[dict[str, Any], Decimal]:
        size = len(json.dumps(kwargs, default=str, ensure_ascii=False).encode())
        input_cost = size * self._in
        wanted = int(kwargs.get("max_output_tokens") or DEFAULT_OUTPUT_TOKENS)
        left = self._limit - self.spent - input_cost
        fits = int(left / self._out) if self._out else wanted
        if left < 0 or fits < min(wanted, MIN_OUTPUT_TOKENS):
            raise OverBudget(
                message="This would go over the AI spending limit, so it was stopped.",
                hint="Try a shorter question or a shorter plan.",
            )
        tokens = min(wanted, fits)
        return {**kwargs, "max_output_tokens": tokens}, input_cost + tokens * self._out

    def _cost(self, response: Any, worst: Decimal) -> Decimal:
        usage = _get(response, "usage")
        if (cost := _num(_get(usage, "cost"))) is not None:
            return Decimal(str(cost))
        tokens_in, tokens_out = (
            _num(_get(usage, "input_tokens")),
            _num(_get(usage, "output_tokens")),
        )
        if tokens_in is None or tokens_out is None:
            return worst
        return Decimal(str(tokens_in)) * self._in + Decimal(str(tokens_out)) * self._out

    def _add(self, cost: Decimal) -> None:
        self.spent += cost
        self._report(self.spent, Decimal(0))

    def create(self, **kwargs: Any) -> Any:
        kwargs, worst = self._affordable(kwargs)
        extra = kwargs.pop("extra_body", None) or {}
        kwargs["extra_body"] = {**extra, "provider": self._routing}
        self._report(self.spent, worst)
        response = self._send(kwargs, worst)
        if kwargs.get("stream"):
            return self._watch(response, worst)
        self._add(self._cost(response, worst))
        return response

    def _send(self, kwargs: dict[str, Any], worst: Decimal) -> Any:
        for wait in (*_RETRY_WAITS, None):
            try:
                return self._inner.responses.create(**kwargs)
            except APIStatusError as err:  # refused, so not billed
                if wait is not None and (err.status_code == 429 or err.status_code >= 500):
                    self._sleep(wait)
                    continue
                self._add(Decimal(0))
                raise
            except APIConnectionError as err:
                never_sent = type(err.__cause__).__name__ in ("ConnectError", "ConnectTimeout")
                self._add(Decimal(0) if never_sent else worst)
                raise
            except TypeError:  # the SDK doesn't know a parameter; nothing was sent
                self._add(Decimal(0))
                raise
            except Exception:
                self._add(worst)
                raise
        raise AssertionError("unreachable")

    def _watch(self, stream: Any, worst: Decimal) -> Iterator[Any]:
        cost = worst  # unless the stream says otherwise before it ends
        try:
            for event in stream:
                if _get(event, "type") in _LAST_EVENTS:
                    cost = self._cost(_get(event, "response"), worst)
                yield event
        finally:
            self._add(cost)
