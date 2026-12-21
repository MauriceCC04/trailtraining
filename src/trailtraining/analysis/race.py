"""Race readiness: is training on track for the goal race?

The goal comes from TRAILTRAINING_PRIMARY_GOAL (free text). Distance and
elevation are parsed when present ("50k trail, 2500m on 2027-05-15"). Targets
are common coaching rules of thumb, reported as guidance, not pass/fail.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Optional

from trailtraining.analysis.labels import FOOT_SPORTS
from trailtraining.util.dates import _as_date

_DISTANCE_WORDS = {
    "half marathon": 21.1,
    "half-marathon": 21.1,
    "marathon": 42.2,
}


def parse_race_goal(goal: str, *, today: Optional[date] = None) -> dict[str, Any]:
    from trailtraining.llm.shared import parse_race_context

    text = goal or ""
    low = text.lower()
    out: dict[str, Any] = dict(parse_race_context(text, today=today)) if text.strip() else {}

    distance: Optional[float] = None
    for word, km in _DISTANCE_WORDS.items():
        if word in low:
            distance = km
            break
    m = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*(k|km|kilometers?|kilometres?)\b", low)
    if m:
        distance = float(m.group(1))
    else:
        m = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*(mi|miles?)\b", low)
        if m:
            distance = round(float(m.group(1)) * 1.609, 1)

    elevation: Optional[float] = None
    m = re.search(
        r"\b(\d{1,2}[,.]?\d{3}|\d{3,4})\s*(m|meters|metres|ft|feet)\b(?!\w)", low.replace("d+", "")
    )
    if m:
        value = float(m.group(1).replace(",", "").replace(".", ""))
        elevation = round(value * 0.3048) if m.group(2) in {"ft", "feet"} else value

    if distance is not None:
        out["distance_km"] = distance
    if elevation is not None:
        out["elevation_m"] = elevation
    return out


def _phase(weeks: int) -> str:
    if weeks <= 2:
        return "taper"
    if weeks <= 6:
        return "peak"
    if weeks <= 12:
        return "build"
    return "base"


def _long_run_target_km(distance_km: float) -> float:
    if distance_km <= 21.1:
        return round(distance_km * 0.9, 1)
    if distance_km <= 42.2:
        return round(min(32.0, distance_km * 0.75), 1)
    # Ultras: a long run of ~30-40 km (often as back-to-back days) is typical.
    return round(min(40.0, max(30.0, distance_km * 0.5)), 1)


def _foot_activities(
    combined: list[dict[str, Any]], start: date, end: date
) -> list[dict[str, Any]]:
    out = []
    for day in combined:
        d = _as_date(day.get("date"))
        if d is None or not (start <= d <= end):
            continue
        for a in day.get("activities") or []:
            if isinstance(a, dict) and a.get("sport_type", a.get("type")) in FOOT_SPORTS:
                out.append({**a, "_date": d})
    return out


def build_race_readiness(
    goal: str,
    combined: list[dict[str, Any]],
    *,
    today: Optional[date] = None,
) -> Optional[dict[str, Any]]:
    today = today or date.today()
    race = parse_race_goal(goal, today=today)
    if not race.get("race_date"):
        return None

    weeks = int(race["weeks_to_race"])
    phase = _phase(weeks)
    checks: list[dict[str, Any]] = []

    last_8w = _foot_activities(combined, today - timedelta(days=56), today)
    longest_km = max(((float(a.get("distance") or 0) / 1000.0) for a in last_8w), default=0.0)
    longest_min = max(((float(a.get("moving_time") or 0) / 60.0) for a in last_8w), default=0.0)

    distance = race.get("distance_km")
    if isinstance(distance, (int, float)):
        target = _long_run_target_km(float(distance))
        status = "on_track" if longest_km >= target else "behind" if phase != "base" else "info"
        checks.append(
            {
                "code": "long_run",
                "status": status,
                "message": (
                    f"Longest run in the last 8 weeks: {longest_km:.1f} km "
                    f"({longest_min / 60:.1f} h). Typical target before a {distance:g} km race: "
                    f"about {target:g} km"
                    + (" (back-to-back long days work too)." if distance > 42.2 else ".")
                ),
            }
        )

    elevation = race.get("elevation_m")
    if isinstance(elevation, (int, float)) and elevation > 0:
        weekly_vert = []
        for w in range(4):
            end = today - timedelta(days=7 * w)
            acts = _foot_activities(combined, end - timedelta(days=6), end)
            weekly_vert.append(sum(float(a.get("total_elevation_gain") or 0) for a in acts))
        best = max(weekly_vert) if weekly_vert else 0.0
        status = (
            "on_track" if best >= elevation else "behind" if phase in {"peak", "build"} else "info"
        )
        checks.append(
            {
                "code": "weekly_vert",
                "status": status,
                "message": (
                    f"Biggest climbing week in the last 4 weeks: {best:.0f} m. A common goal is "
                    f"to reach roughly the race's {elevation:.0f} m in a week before tapering."
                ),
            }
        )

    if phase == "taper":
        recent = _foot_activities(combined, today - timedelta(days=6), today)
        before = _foot_activities(combined, today - timedelta(days=34), today - timedelta(days=7))
        recent_h = sum(float(a.get("moving_time") or 0) for a in recent) / 3600.0
        before_h = sum(float(a.get("moving_time") or 0) for a in before) / 3600.0 / 4.0
        if before_h > 0:
            cut = 100.0 * (1 - recent_h / before_h)
            status = "on_track" if 20 <= cut <= 60 else "info"
            checks.append(
                {
                    "code": "taper",
                    "status": status,
                    "message": (
                        f"Last 7 days: {recent_h:.1f} h on foot vs {before_h:.1f} h/week before "
                        f"({cut:.0f}% less). Tapers usually cut volume by about 20-50% "
                        "while keeping some short, sharp efforts."
                    ),
                }
            )

    return {**race, "phase": phase, "checks": checks}
