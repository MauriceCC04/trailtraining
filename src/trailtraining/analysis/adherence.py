"""Planned vs actual: how closely recent training followed the plan."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Optional

from trailtraining.analysis.labels import is_hard_session
from trailtraining.util.dates import _as_date

DONE_RATIO = 0.75
PARTIAL_RATIO = 0.25
REST_DAY_TOLERANCE_MIN = 30  # a short easy spin on a rest day still counts as rest


def load_latest_plan(prompting_dir: Path) -> Optional[dict[str, Any]]:
    """The plan the user would export (selected > revised > coach, newest wins)."""
    from trailtraining.ics_export import find_latest_plan
    from trailtraining.util.errors import TrailTrainingError
    from trailtraining.util.state import load_json

    try:
        path = find_latest_plan(str(prompting_dir))
        plan = load_json(path, default=None)
    except TrailTrainingError:
        return None
    if not isinstance(plan, dict):
        return None
    plan.setdefault("_source_file", path.name)
    return plan


def _plan_days(plan: dict[str, Any]) -> list[dict[str, Any]]:
    days = (plan.get("plan") or {}).get("days") or []
    return [d for d in days if isinstance(d, dict) and _as_date(d.get("date"))]


def _activities_by_date(combined: list[dict[str, Any]]) -> dict[date, list[dict[str, Any]]]:
    out: dict[date, list[dict[str, Any]]] = {}
    for day in combined:
        d = _as_date(day.get("date"))
        if d is None:
            continue
        acts = [a for a in (day.get("activities") or []) if isinstance(a, dict)]
        out.setdefault(d, []).extend(acts)
    return out


def _minutes(activities: list[dict[str, Any]]) -> float:
    total = 0.0
    for a in activities:
        mv = a.get("moving_time")
        if isinstance(mv, (int, float)) and not isinstance(mv, bool) and mv > 0:
            total += float(mv) / 60.0
    return total


def compare_day(planned: dict[str, Any], actual: list[dict[str, Any]]) -> dict[str, Any]:
    planned_min = float(planned.get("duration_minutes") or 0)
    actual_min = _minutes(actual)
    is_rest = bool(planned.get("is_rest_day")) or planned_min <= 0
    is_key = bool(planned.get("is_hard_day"))
    did_hard = any(is_hard_session(a) for a in actual)

    if is_rest:
        status = "rest" if actual_min <= REST_DAY_TOLERANCE_MIN and not did_hard else "extra"
    elif actual_min <= 0:
        status = "missed"
    else:
        ratio = actual_min / planned_min if planned_min else 1.0
        if ratio >= DONE_RATIO:
            status = "done"
        elif ratio >= PARTIAL_RATIO:
            status = "partial"
        else:
            status = "missed"

    return {
        "date": str(planned.get("date"))[:10],
        "planned_session": planned.get("session_type"),
        "planned_title": planned.get("title"),
        "planned_minutes": round(planned_min),
        "actual_minutes": round(actual_min),
        "actual_labels": [a.get("session_label") for a in actual if a.get("session_label")],
        "key_session": is_key,
        "key_session_done": (did_hard or status == "done") if is_key else None,
        "status": status,
    }


def build_adherence(
    plan: Optional[dict[str, Any]],
    combined: list[dict[str, Any]],
    *,
    through: Optional[date] = None,
) -> Optional[dict[str, Any]]:
    """Compare plan days up to ``through`` (default: last day with data)."""
    if not plan:
        return None
    days = _plan_days(plan)
    if not days:
        return None

    acts = _activities_by_date(combined)
    last_data = max(acts) if acts else None
    cutoff = through or last_data
    if cutoff is None:
        return None

    elapsed = [d for d in days if (pd := _as_date(d.get("date"))) is not None and pd <= cutoff]
    upcoming = [d for d in days if (pd := _as_date(d.get("date"))) is not None and pd > cutoff]
    rows = [compare_day(d, acts.get(_as_date(d.get("date")) or date.min, [])) for d in elapsed]

    training_rows = [r for r in rows if r["status"] in {"done", "partial", "missed"}]
    key_rows = [r for r in rows if r["key_session"]]
    planned_min = sum(r["planned_minutes"] for r in rows)
    actual_min = sum(r["actual_minutes"] for r in rows)

    summary = {
        "days_elapsed": len(rows),
        "days_remaining": len(upcoming),
        "sessions_done": sum(1 for r in training_rows if r["status"] == "done"),
        "sessions_partial": sum(1 for r in training_rows if r["status"] == "partial"),
        "sessions_missed": sum(1 for r in training_rows if r["status"] == "missed"),
        "sessions_planned": len(training_rows),
        "rest_days_trained": sum(1 for r in rows if r["status"] == "extra"),
        "key_sessions_done": sum(1 for r in key_rows if r["key_session_done"]),
        "key_sessions_planned": len(key_rows),
        "planned_minutes": planned_min,
        "actual_minutes": actual_min,
        "volume_pct": round(100.0 * actual_min / planned_min) if planned_min else None,
        "completion_pct": (
            round(
                100.0
                * (
                    sum(1 for r in training_rows if r["status"] == "done")
                    + 0.5 * sum(1 for r in training_rows if r["status"] == "partial")
                )
                / len(training_rows)
            )
            if training_rows
            else None
        ),
    }
    return {
        "plan_file": plan.get("_source_file"),
        "plan_start": str((plan.get("meta") or {}).get("plan_start") or days[0].get("date"))[:10],
        "through": cutoff.isoformat(),
        "summary": summary,
        "days": rows,
        "upcoming": [
            {
                "date": str(d.get("date"))[:10],
                "session_type": d.get("session_type"),
                "title": d.get("title"),
                "duration_minutes": d.get("duration_minutes"),
                "is_hard_day": bool(d.get("is_hard_day")),
            }
            for d in upcoming
        ],
    }
