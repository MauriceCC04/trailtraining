"""Track AI usage (calls, tokens, cost when OpenRouter reports it).

Every response is recorded for the current command (summarised when the command
ends) and appended to ``<data folder>/llm_usage.jsonl`` for `trailtraining usage`.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

_SESSION: list[dict[str, Any]] = []
_CONTEXT: dict[str, str] = {}


def set_context(*, command: Optional[str] = None) -> None:
    if command:
        _CONTEXT["command"] = command


def reset_session() -> None:
    _SESSION.clear()


def session_records() -> list[dict[str, Any]]:
    return list(_SESSION)


def _get(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    value = getattr(obj, name, None)
    if value is None:
        extra = getattr(obj, "model_extra", None)
        if isinstance(extra, dict):
            value = extra.get(name)
    return value


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def log_path() -> Path:
    from trailtraining import config

    return Path(config.base_dir()) / "llm_usage.jsonl"


def record(response: Any, *, model: Optional[str]) -> None:
    usage = _get(response, "usage")
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "profile": os.getenv("TRAILTRAINING_PROFILE", "default"),
        "command": _CONTEXT.get("command"),
        "model": model or _get(response, "model"),
        "input_tokens": int(_num(_get(usage, "input_tokens") or _get(usage, "prompt_tokens")) or 0),
        "output_tokens": int(
            _num(_get(usage, "output_tokens") or _get(usage, "completion_tokens")) or 0
        ),
        "cost_usd": _num(_get(usage, "cost")),
    }
    _SESSION.append(entry)
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as err:  # never fail a run because of the usage log
        log.debug("Could not write usage log: %s", err)


def _summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    costs = [r["cost_usd"] for r in records if isinstance(r.get("cost_usd"), (int, float))]
    return {
        "calls": len(records),
        "input_tokens": sum(int(r.get("input_tokens") or 0) for r in records),
        "output_tokens": sum(int(r.get("output_tokens") or 0) for r in records),
        "cost_usd": round(sum(costs), 4) if costs else None,
        "cost_complete": len(costs) == len(records),
    }


def format_summary(summary: dict[str, Any]) -> str:
    text = (
        f"{summary['calls']} call(s) · {summary['input_tokens']:,} tokens in / "
        f"{summary['output_tokens']:,} out"
    )
    if summary.get("cost_usd") is not None:
        text += f" · ${summary['cost_usd']:.3f}" + ("" if summary.get("cost_complete") else "+")
    return text


def session_summary_line() -> Optional[str]:
    if not _SESSION:
        return None
    return "AI usage: " + format_summary(_summarise(_SESSION))


def read_log(days: int = 30) -> list[dict[str, Any]]:
    path = log_path()
    if not path.exists():
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            ts = datetime.fromisoformat(rec["ts"])
        except (ValueError, KeyError, TypeError):
            continue
        if ts >= cutoff:
            out.append(rec)
    return out


def usage_report(days: int = 30) -> dict[str, Any]:
    records = read_log(days)
    by_command: dict[str, list[dict[str, Any]]] = {}
    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_command.setdefault(str(r.get("command") or "?"), []).append(r)
        by_model.setdefault(str(r.get("model") or "?"), []).append(r)
    return {
        "days": days,
        "total": _summarise(records),
        "by_command": {k: _summarise(v) for k, v in sorted(by_command.items())},
        "by_model": {k: _summarise(v) for k, v in sorted(by_model.items())},
    }
