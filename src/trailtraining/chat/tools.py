"""What the chat's AI can look up. The app does the arithmetic; the AI only explains it."""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Optional

from trailtraining.chat.data import HOW_TO_ADD_ACTIVITIES, TrainingView
from trailtraining.util.dates import _as_date

MAX_ROWS = 50
MAX_RESULT_CHARS = 24_000
NO_GOAL_CLI = '`trailtraining goal set "..."` saves one.'


class ToolInputError(ValueError):
    """The AI asked for something impossible; the message goes back to it."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[TrainingView, dict[str, Any]], dict[str, Any]]
    label: Callable[[dict[str, Any]], str]  # shown to the person while it runs


# --- helpers --------------------------------------------------------------------


def _date(args: dict[str, Any], key: str, default: Optional[date] = None) -> date:
    raw = args.get(key)
    if raw in (None, "") and default is not None:
        return default
    try:
        return date.fromisoformat(str(raw).strip())
    except ValueError as err:
        raise ToolInputError(f"{key} must be a date like 2026-10-31, got {raw!r}") from err


def _span(args: dict[str, Any], start: str = "start", end: str = "end") -> tuple[date, date]:
    first, last = _date(args, start), _date(args, end)
    if first > last:
        raise ToolInputError(f"{start} ({first}) is after {end} ({last})")
    return first, last


def _family(activity: dict[str, Any]) -> str:
    return str(activity.get("sport_family") or activity.get("sport_type") or "").lower()


def _sport_ok(activity: dict[str, Any], sport: Any) -> bool:
    wanted = str(sport or "").strip().lower()
    if wanted in ("", "all", "any"):
        return True
    kind = str(activity.get("sport_type") or activity.get("type") or "").lower()
    return wanted in (kind, _family(activity)) or wanted.replace(" ", "") == kind


def _acts(
    view: TrainingView, first: date, last: date, sport: Any = None
) -> list[tuple[date, dict[str, Any]]]:
    out = []
    for day in view.combined:
        d = _as_date(day["date"])
        if d is not None and first <= d <= last:
            out += [(d, a) for a in day["activities"] if _sport_ok(a, sport)]
    return out


def _num(activity: dict[str, Any], key: str) -> float:
    value = activity.get(key)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _row(d: date, a: dict[str, Any]) -> dict[str, Any]:
    minutes, km = _num(a, "moving_time") / 60, _num(a, "distance") / 1000
    climb = a.get("total_elevation_gain")
    row: dict[str, Any] = {
        "id": str(a.get("id")),
        "date": d.isoformat(),
        "weekday": d.strftime("%a"),
        "name": str(a.get("name") or "")[:80],
        "sport": a.get("sport_type"),
        "session_type": a.get("session_label"),
        "minutes": round(minutes),
        "km": round(km, 1),
        "climb_m": round(climb) if isinstance(climb, (int, float)) else None,
        "avg_hr": a.get("average_heartrate"),
        "max_hr": a.get("max_heartrate"),
        "load_effort_hours": round(_num(a, "training_load_hours"), 2),
    }
    if km > 0.5 and minutes > 0:
        if _family(a) in ("run", "hike", "trailrun", "walk"):
            pace = minutes / km
            row["pace_min_per_km"] = f"{int(pace)}:{int(pace % 1 * 60):02d}"
        else:
            row["speed_kmh"] = round(km / (minutes / 60), 1)
        if climb:
            row["climb_m_per_km"] = round(climb / km)
    return row


def _totals(rows: list[tuple[date, dict[str, Any]]], first: date, last: date) -> dict[str, Any]:
    from trailtraining.analysis.labels import is_hard_session

    acts = [a for _, a in rows]
    weeks = ((last - first).days + 1) / 7
    hours = sum(_num(a, "moving_time") for a in acts) / 3600
    km = sum(_num(a, "distance") for a in acts) / 1000
    climb = sum(_num(a, "total_elevation_gain") for a in acts)
    load = sum(_num(a, "training_load_hours") for a in acts)
    heart = [(_num(a, "average_heartrate"), _num(a, "moving_time")) for a in acts]
    heart = [(hr, t) for hr, t in heart if hr > 0 and t > 0]
    longest = max(rows, key=lambda r: _num(r[1], "moving_time"), default=None)
    by_sport: dict[str, int] = {}
    for a in acts:
        by_sport[str(a.get("sport_type"))] = by_sport.get(str(a.get("sport_type")), 0) + 1
    return {
        "start": first.isoformat(),
        "end": last.isoformat(),
        "weeks": round(weeks, 1),
        "sessions": len(acts),
        "sessions_by_sport": by_sport,
        "hard_sessions": sum(1 for a in acts if is_hard_session(a)),
        "hours": round(hours, 1),
        "km": round(km, 1),
        "climb_m": round(climb),
        "load_effort_hours": round(load, 1),
        "avg_hours_per_week": round(hours / weeks, 1),
        "avg_km_per_week": round(km / weeks, 1),
        "avg_climb_m_per_week": round(climb / weeks),
        "avg_hr": round(sum(hr * t for hr, t in heart) / sum(t for _, t in heart))
        if heart
        else None,
        "longest": _row(*longest) if longest else None,
    }


def _sleep(view: TrainingView, first: date, last: date) -> dict[str, Any]:
    from trailtraining.analysis.wellness import wellness_value

    keys = {
        "sleepTimeSeconds": "sleep_h",
        "restingHeartRate": "resting_hr",
        "avgOvernightHrv": "hrv",
    }
    daily = []
    for day in view.combined:
        d = _as_date(day["date"])
        if d is None or not first <= d <= last:
            continue
        row: dict[str, Any] = {"date": d.isoformat()}
        for source, name in keys.items():
            value = wellness_value(day, source)
            if value is not None and value > 0:
                row[name] = round(value / 3600, 1) if name == "sleep_h" else round(value)
        if len(row) > 1:
            daily.append(row)
    out: dict[str, Any] = {"nights_with_data": len(daily)}
    for name in keys.values():
        values = [r[name] for r in daily if name in r]
        out[f"avg_{name}"] = round(statistics.mean(values), 1) if values else None
    out["daily"] = daily
    return out


# --- tools ----------------------------------------------------------------------


def _need_activities(view: TrainingView) -> Optional[dict[str, Any]]:
    return None if view.activities else {"unavailable": HOW_TO_ADD_ACTIVITIES}


def list_activities(view: TrainingView, args: dict[str, Any]) -> dict[str, Any]:
    if missing := _need_activities(view):
        return missing
    first, last = _span(args)
    rows = [_row(d, a) for d, a in _acts(view, first, last, args.get("sport"))]
    minimum = args.get("min_minutes")
    if isinstance(minimum, (int, float)):
        rows = [r for r in rows if r["minutes"] >= minimum]
    if text := str(args.get("name_contains") or "").strip().lower():
        rows = [r for r in rows if text in r["name"].lower()]
    sort = str(args.get("sort_by") or "newest")
    keys = {"longest": "minutes", "distance": "km", "climb": "climb_m", "load": "load_effort_hours"}
    if sort in keys:
        rows.sort(key=lambda r: r[keys[sort]] or 0, reverse=True)
    else:
        rows.reverse()
    limit = args.get("limit")
    limit = max(1, min(int(limit), MAX_ROWS)) if isinstance(limit, (int, float)) else 20
    return {"matching": len(rows), "shown": min(limit, len(rows)), "activities": rows[:limit]}


def summarize_period(view: TrainingView, args: dict[str, Any]) -> dict[str, Any]:
    if missing := _need_activities(view):
        return missing
    first, last = _span(args)
    sport = args.get("sport")
    out = _totals(_acts(view, first, last, sport), first, last)
    if (last - first).days <= 370:
        weeks = []
        monday = first - timedelta(days=first.weekday())
        while monday <= last:
            sunday = monday + timedelta(days=6)
            t = _totals(_acts(view, max(monday, first), min(sunday, last), sport), monday, sunday)
            keep = ("sessions", "hard_sessions", "hours", "km", "climb_m", "load_effort_hours")
            weeks.append(
                {
                    "week_start": monday.isoformat(),
                    **{k: t[k] for k in keep},
                    "longest_min": (t["longest"] or {}).get("minutes"),
                    **({} if monday >= first and sunday <= last else {"partial_week": True}),
                }
            )
            monday += timedelta(days=7)
        out["by_week"] = weeks
    return out


def compare_periods(view: TrainingView, args: dict[str, Any]) -> dict[str, Any]:
    if missing := _need_activities(view):
        return missing
    a_first, a_last = _span(args, "a_start", "a_end")
    b_first, b_last = _span(args, "b_start", "b_end")
    sport = args.get("sport")
    a = _totals(_acts(view, a_first, a_last, sport), a_first, a_last)
    b = _totals(_acts(view, b_first, b_last, sport), b_first, b_last)
    change = {}
    for key in ("avg_hours_per_week", "avg_km_per_week", "avg_climb_m_per_week", "avg_hr"):
        if isinstance(a[key], (int, float)) and isinstance(b[key], (int, float)):
            change[key] = {
                "b_minus_a": round(b[key] - a[key], 1),
                "percent": round(100 * (b[key] - a[key]) / a[key]) if a[key] else None,
            }
    recovery = {}
    for name, first, last in (("a", a_first, a_last), ("b", b_first, b_last)):
        recovery[name] = {k: v for k, v in _sleep(view, first, last).items() if k != "daily"}
    return {"a": a, "b": b, "change_from_a_to_b": change, "recovery": recovery}


def sleep_and_recovery(view: TrainingView, args: dict[str, Any]) -> dict[str, Any]:
    first, last = _span(args)
    out = _sleep(view, first, last)
    if len(out["daily"]) > 45:
        out["daily"] = "left out for a long period; ask for 45 days or fewer to see each night"
    return out


def training_status(view: TrainingView, _args: dict[str, Any]) -> dict[str, Any]:
    from trailtraining.analysis.status import build_status_report
    from trailtraining.forecast.forecast import compute_readiness_and_risk

    if not view.combined:
        return {"unavailable": "No data has been downloaded yet."}
    if missing := _need_activities(view):
        week = _sleep(view, view.today - timedelta(days=6), view.today)
        return {**missing, "last_7_days_recovery": week}
    report = build_status_report(view.combined, today=view.today, plan=view.plan)
    forecast = compute_readiness_and_risk(view.combined)
    pattern = report.get("pattern")
    return {
        "as_of": report["as_of"],
        "readiness": {
            "score": round(forecast.readiness_score),
            "status": forecast.readiness_status,
            "overreach_risk": round(forecast.overreach_risk_score),
            "overreach_level": forecast.overreach_risk_level,
        },
        "current": report["current"],
        "usual_hard_and_easy_weeks": pattern,
        "flags": report["flags"],
        "race": report["race"],
    }


_PLAN_FIELDS = (
    "date",
    "sport",
    "session_type",
    "is_hard_day",
    "is_rest_day",
    "duration_minutes",
    "title",
    "target_intensity",
    "terrain",
    "workout",
)


def _plan_rows(view: TrainingView) -> list[dict[str, Any]]:
    # Only the sessions: the plan's comments quote numbers that came from Strava.
    days = ((view.plan or {}).get("plan") or {}).get("days") or []
    rows = [{k: d[k] for k in _PLAN_FIELDS if k in d} for d in days if isinstance(d, dict)]
    for r in rows:
        r["date"] = str(r.get("date"))[:10]
    return rows


def _no_plan(view: TrainingView) -> str:
    how = "The Plan page makes one." if view.hosted else "`trailtraining coach` makes one."
    return f"There is no saved plan. {how}"


def current_plan(view: TrainingView, args: dict[str, Any]) -> dict[str, Any]:
    from trailtraining.analysis.adherence import compare_day

    rows = _plan_rows(view)
    if not rows:
        return {"unavailable": _no_plan(view)}
    first = _date(args, "start", _as_date(rows[0]["date"]) or view.today)
    last = _date(args, "end", _as_date(rows[-1]["date"]) or view.today)
    out = []
    for r in rows:
        d = _as_date(r["date"])
        if d is None or not first <= d <= last:
            continue
        if d < view.today and view.activities:
            done = compare_day(r, [a for _, a in _acts(view, d, d)])
            r = {**r, "what_happened": done["status"], "actual_minutes": done["actual_minutes"]}
        out.append(r)
    return {"plan_starts": rows[0]["date"], "plan_ends": rows[-1]["date"], "days": out}


def plan_compared_with_history(view: TrainingView, _args: dict[str, Any]) -> dict[str, Any]:
    from trailtraining.metrics.load_pattern import build_load_pattern

    rows = _plan_rows(view)
    if not rows:
        return {"unavailable": _no_plan(view)}
    if missing := _need_activities(view):
        return missing
    weeks = []
    for i in range(0, len(rows), 7):
        block = rows[i : i + 7]
        minutes = [float(d.get("duration_minutes") or 0) for d in block]
        weeks.append(
            {
                "starts": block[0]["date"],
                "days": len(block),
                "hours": round(sum(minutes) / 60, 1),
                "longest_min": round(max(minutes)),
                "hard_sessions": sum(1 for d in block if d.get("is_hard_day")),
                "hard_session_details": [d.get("workout") for d in block if d.get("is_hard_day")],
            }
        )
    first = view.today - timedelta(weeks=16)
    history = summarize_period(view, {"start": first.isoformat(), "end": view.today.isoformat()})
    longest = list_activities(
        view,
        {"start": first.isoformat(), "end": view.today.isoformat(), "sort_by": "climb", "limit": 5},
    )
    return {
        "planned_weeks": weeks,
        "different_sessions_planned": len({str(d.get("workout")) for d in rows}),
        "last_16_weeks": history.get("by_week"),
        "usual_hard_week": build_load_pattern(view.combined, today=view.today),
        "biggest_climbing_days": longest["activities"],
    }


def goals(view: TrainingView, _args: dict[str, Any]) -> dict[str, Any]:
    from trailtraining.goal import active_goals, describe_goal

    found = active_goals(view.today).goals
    if not found:
        how = "It can be added on the Plan page." if view.hosted else NO_GOAL_CLI
        return {"unavailable": f"No goal is set. {how}"}
    return {"goals": ["\n".join(describe_goal(g, today=view.today)) for g in found]}


def fueling_targets(view: TrainingView, args: dict[str, Any]) -> dict[str, Any]:
    from trailtraining.nutrition.targets import build_nutrition_targets

    out = build_nutrition_targets(view.plan, view.combined, today=view.today)
    first = _date(args, "start", view.today).isoformat()
    last = _date(args, "end", view.today + timedelta(days=6)).isoformat()
    out["days"] = [d for d in out["days"] if first <= str(d.get("date"))[:10] <= last]
    return out


# --- registry -------------------------------------------------------------------

_DAY = {"type": "string", "description": "YYYY-MM-DD"}
_SPORT = {
    "type": "string",
    "description": "Optional: run, ride, swim, hike..., or an exact type such as TrailRun.",
}


def _schema(properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def _nice(value: Any) -> str:
    d = _as_date(value)
    return f"{d.day} {d.strftime('%b %Y')}" if d else "?"


def _range(args: dict[str, Any], start: str = "start", end: str = "end") -> str:
    first, last = _nice(args.get(start)), _nice(args.get(end))
    if first == last:
        return first
    if first[-4:] == last[-4:]:
        first = first[:-5]
    return f"{first} to {last}"


TOOLS: tuple[Tool, ...] = (
    Tool(
        "list_activities",
        "Individual sessions between two dates, with time, distance, climbing, heart rate and "
        "load. Use sort_by to find the longest or hilliest.",
        _schema(
            {
                "start": _DAY,
                "end": _DAY,
                "sport": _SPORT,
                "min_minutes": {"type": "number"},
                "name_contains": {"type": "string"},
                "sort_by": {
                    "type": "string",
                    "enum": ["newest", "longest", "distance", "climb", "load"],
                },
                "limit": {"type": "integer", "description": f"At most {MAX_ROWS}; default 20."},
            },
            ("start", "end"),
        ),
        list_activities,
        lambda a: f"sessions, {_range(a)}",
    ),
    Tool(
        "summarize_period",
        "Totals and weekly breakdown for a period: hours, km, climbing, load, hard sessions.",
        _schema({"start": _DAY, "end": _DAY, "sport": _SPORT}, ("start", "end")),
        summarize_period,
        lambda a: f"totals, {_range(a)}",
    ),
    Tool(
        "compare_periods",
        "Compare two periods (a = earlier, b = later): training per week, heart rate, sleep and "
        "recovery, with the differences already calculated.",
        _schema(
            {"a_start": _DAY, "a_end": _DAY, "b_start": _DAY, "b_end": _DAY, "sport": _SPORT},
            ("a_start", "a_end", "b_start", "b_end"),
        ),
        compare_periods,
        lambda a: f"{_range(a, 'a_start', 'a_end')} against {_range(a, 'b_start', 'b_end')}",
    ),
    Tool(
        "sleep_and_recovery",
        "Sleep, resting heart rate and HRV for a period, averaged and per night.",
        _schema({"start": _DAY, "end": _DAY}, ("start", "end")),
        sleep_and_recovery,
        lambda a: f"sleep and recovery, {_range(a)}",
    ),
    Tool(
        "training_status",
        "Where things stand now: readiness, fitness, fatigue, load trend, intensity mix, usual "
        "hard and easy weeks, warnings and race checks.",
        _schema({}),
        training_status,
        lambda _a: "current status",
    ),
    Tool(
        "current_plan",
        "The saved training plan day by day, with what actually happened on past days.",
        _schema({"start": _DAY, "end": _DAY}),
        current_plan,
        lambda _a: "your plan",
    ),
    Tool(
        "plan_compared_with_history",
        "Is the plan harder, easier or just a repeat of recent training? Planned weeks next to "
        "the last 16 real weeks and the biggest climbing days.",
        _schema({}),
        plan_compared_with_history,
        lambda _a: "your plan against your last 16 weeks",
    ),
    Tool(
        "goals", "The saved goals and target events.", _schema({}), goals, lambda _a: "your goals"
    ),
    Tool(
        "fueling_targets",
        "Carbohydrate, protein and during-session fueling targets for planned days, and for the "
        "race when one is dated.",
        _schema({"start": _DAY, "end": _DAY}),
        fueling_targets,
        lambda _a: "fueling targets",
    ),
)
BY_NAME = {t.name: t for t in TOOLS}


def definitions() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
            "strict": False,
        }
        for t in TOOLS
    ]


def label_for(name: str, args: dict[str, Any]) -> str:
    tool = BY_NAME.get(name)
    return tool.label(args) if tool else name


def run_tool(view: TrainingView, name: str, args: dict[str, Any]) -> str:
    """The result as JSON text for the AI. Problems are returned, never raised."""
    tool = BY_NAME.get(name)
    if tool is None:
        return json.dumps({"error": f"Unknown tool {name!r}"})
    try:
        result = tool.run(view, args)
    except ToolInputError as err:
        return json.dumps({"error": str(err)})
    if view.activity_range:
        result = {
            **result,
            "activities_available": "{} to {}".format(*view.activity_range),
        }
    if view.from_strava and view.activities:
        result["note"] = view.notice()
    text = json.dumps(result, ensure_ascii=False, default=str, separators=(",", ":"))
    if len(text) > MAX_RESULT_CHARS:
        return json.dumps(
            {"error": "Too much data at once. Ask for a shorter period or fewer rows."}
        )
    return text
