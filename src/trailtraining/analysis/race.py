"""Race readiness: is training on track for the goal event?

The goal comes from goals.json (``trailtraining goal set``) or, for older
profiles, TRAILTRAINING_PRIMARY_GOAL. Which checks run depends on the goal's
sport (see ``trailtraining.sports``): longest run or ride, climbing, swim
frequency, and a taper check close to the event. Targets are common coaching
rules of thumb, reported as guidance, not pass/fail.
"""

from __future__ import annotations

import re
import statistics
from datetime import date, timedelta
from typing import Any, Optional, Union

from trailtraining import sports
from trailtraining.goal import Goal, GoalSet, goals_for, parse_goal_text
from trailtraining.util.dates import _as_date

GoalInput = Union[str, Goal, GoalSet, None]
TRANSITION_HOURS = 0.08  # per transition in multisport events


def parse_race_goal(goal: str, *, today: Optional[date] = None) -> dict[str, Any]:
    """Date, distance and climbing from free text (kept for older callers)."""
    today = today or date.today()
    if not (goal or "").strip():
        return {}
    return race_info(parse_goal_text(goal, today=today), today=today) or _undated(goal, today)


def _undated(goal: str, today: date) -> dict[str, Any]:
    g = parse_goal_text(goal, today=today)
    out: dict[str, Any] = {}
    if g.event.distance_km:
        out["distance_km"] = g.event.distance_km
    if g.event.elevation_m:
        out["elevation_m"] = g.event.elevation_m
    return out


def race_info(goal: Optional[Goal], *, today: Optional[date] = None) -> dict[str, Any]:
    """The event fields the checks, fueling and prompts use. Empty if undated or past."""
    today = today or date.today()
    if goal is None:
        return {}
    d = goal.event.as_date()
    if d is None or d < today:
        return {}
    days = (d - today).days
    out: dict[str, Any] = {
        "race_date": d.isoformat(),
        "weeks_to_race": days // 7,
        "days_to_race": days,
        "is_approximate": goal.event.approximate_date,
        "name": goal.title(),
        "kind": goal.event.kind,
        "priority": goal.priority,
        "sport_profile": goal.profile,
        "sports": list(goal.sports),
    }
    if goal.event.distance_km:
        out["distance_km"] = goal.event.distance_km
    if goal.event.elevation_m:
        out["elevation_m"] = goal.event.elevation_m
    if goal.event.legs:
        out["legs"] = [
            {"sport": leg.sport, "distance_km": leg.distance_km} for leg in goal.event.legs
        ]
    if goal.event.target_time:
        out["target_time"] = goal.event.target_time
    if goal.event.expected_hours:
        out["athlete_expected_hours"] = goal.event.expected_hours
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


def _activities(
    combined: list[dict[str, Any]], start: date, end: date, families: set[str]
) -> list[dict[str, Any]]:
    out = []
    for day in combined:
        d = _as_date(day.get("date"))
        if d is None or not (start <= d <= end):
            continue
        for a in day.get("activities") or []:
            if isinstance(a, dict) and sports.activity_family(a) in families:
                out.append({**a, "_date": d})
    return out


def _check_families(fam: str) -> set[str]:
    # Hiking counts toward running checks for trail goals (and vice versa).
    return {"run", "hike"} if fam in {"run", "hike"} else {fam}


# --- duration estimate -------------------------------------------------------------------


def _parse_hours(text: str) -> Optional[float]:
    m = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", text or "")
    if m:
        return int(m.group(1)) + int(m.group(2)) / 60 + int(m.group(3) or 0) / 3600
    m = re.search(r"(\d{1,2}(?:\.\d+)?)\s*(?:h|hrs?|hours?)", text or "")
    return float(m.group(1)) if m else None


def _family_profile(fam: str) -> sports.SportProfile:
    pid = {"run": "run", "ride": "ride", "swim": "swim", "hike": "hike", "row": "row", "ski": "ski"}
    return sports.get_profile(pid.get(fam, "generic"))


def estimate_leg_hours(
    fam: str, distance_km: float, elevation_m: float, combined: list[dict[str, Any]]
) -> tuple[Optional[float], str]:
    """Rough duration from recent sessions of this sport, scaled to the distance.

    Climbing adds distance-equivalent (running: 1 km per 100 m; cycling: 1.5 km).
    Running is slowed with Riegel's exponent for longer distances.
    """
    prof = _family_profile(fam)
    climb = prof.climb_km_per_100m
    target_km = distance_km + elevation_m / 100.0 * climb
    efforts: list[tuple[float, float]] = []
    min_km = {"run": 5.0, "ride": 20.0, "swim": 0.5}.get(fam, 2.0)
    for day in combined[-84:]:
        for a in day.get("activities") or []:
            if not isinstance(a, dict) or sports.activity_family(a) not in _check_families(fam):
                continue
            km = float(a.get("distance") or 0) / 1000.0
            hours = float(a.get("moving_time") or 0) / 3600.0
            if km >= min_km and hours > 0:
                efforts.append(
                    (km + float(a.get("total_elevation_gain") or 0) / 100.0 * climb, hours)
                )
    exponent = 1.06 if fam in {"run", "hike"} else 1.03
    if len(efforts) >= 3:
        ref_km, ref_h = max(efforts, key=lambda p: p[0])
        median_pace = statistics.median(h / k for k, h in efforts)
        ref_h = max(ref_h, float(median_pace) * ref_km)
        return float(
            round(ref_h * (target_km / ref_km) ** exponent, 1)
        ), "estimated from recent sessions"
    if prof.default_speed_kmh:
        return float(
            round(target_km / prof.default_speed_kmh, 1)
        ), "typical speed, no recent reference"
    return None, "unknown"


def estimate_event_hours(
    race: dict[str, Any], combined: list[dict[str, Any]]
) -> tuple[Optional[float], str]:
    if race.get("athlete_expected_hours"):
        return float(race["athlete_expected_hours"]), "your estimate"
    if hours := _parse_hours(str(race.get("target_time") or "")):
        return round(hours, 1), "your target time"
    legs = race.get("legs") or []
    if legs and all(leg.get("distance_km") for leg in legs):
        total, sources = 0.0, set()
        for leg in legs:
            h, src = estimate_leg_hours(str(leg["sport"]), float(leg["distance_km"]), 0.0, combined)
            if h is None:
                return None, "unknown"
            total += h
            sources.add(src)
        total += TRANSITION_HOURS * (len(legs) - 1)
        return round(total, 1), "; ".join(sorted(sources))
    distance = race.get("distance_km")
    if not isinstance(distance, (int, float)) or distance <= 0:
        return None, "unknown"
    fam = (race.get("sports") or ["run"])[0]
    return estimate_leg_hours(fam, float(distance), float(race.get("elevation_m") or 0), combined)


# --- checks ---------------------------------------------------------------------------------


def _leg_distance(race: dict[str, Any], fam: str) -> Optional[float]:
    for leg in race.get("legs") or []:
        if leg.get("sport") == fam and leg.get("distance_km"):
            return float(leg["distance_km"])
    if (race.get("sports") or [None])[0] == fam or not race.get("legs"):
        d = race.get("distance_km")
        return float(d) if isinstance(d, (int, float)) else None
    return None


def _leg_hours(
    race: dict[str, Any], fam: str, event_hours: Optional[float], combined: Any
) -> Optional[float]:
    if race.get("legs"):
        dist = _leg_distance(race, fam)
        if dist:
            return estimate_leg_hours(fam, dist, 0.0, combined)[0]
        return None
    return event_hours


def _run_check(
    check: sports.ReadinessCheck,
    race: dict[str, Any],
    combined: list[dict[str, Any]],
    today: date,
    phase: str,
    event_hours: Optional[float],
) -> Optional[dict[str, Any]]:
    fams = _check_families(check.family)
    behind = "behind" if phase != "base" else "info"
    last_8w = _activities(combined, today - timedelta(days=56), today, fams)
    noun = check.label or f"long {check.family}"

    if check.kind == "longest_distance":
        dist = _leg_distance(race, check.family)
        if not dist:
            return None
        if check.family == "run":
            target = _long_run_target_km(dist)
        else:
            target = dist * check.share
            if check.cap:
                target = min(target, check.cap)
        target = round(target, 1)
        longest_km = max(((float(a.get("distance") or 0) / 1000.0) for a in last_8w), default=0.0)
        longest_h = max(((float(a.get("moving_time") or 0) / 3600.0) for a in last_8w), default=0.0)
        code = "long_run" if check.family == "run" else f"long_{check.family}"
        sport_name = {"run": "run", "swim": "swim", "ride": "ride"}.get(check.family, "session")
        extra = (
            " (back-to-back long days work too)." if check.family == "run" and dist > 42.2 else "."
        )
        return {
            "code": code,
            "status": "on_track" if longest_km >= target else behind,
            "message": (
                f"Longest {sport_name} in the last 8 weeks: {longest_km:.1f} km ({longest_h:.1f} h). "
                f"Typical target before a {dist:g} km event: about {target:g} km{extra}"
            ),
        }

    if check.kind == "longest_session":
        hours = _leg_hours(race, check.family, event_hours, combined)
        if not hours:
            return None
        target = hours * check.share
        if check.cap:
            target = min(target, check.cap)
        if check.floor:
            target = max(target, check.floor)
        target = round(target, 1)
        longest_h = max(((float(a.get("moving_time") or 0) / 3600.0) for a in last_8w), default=0.0)
        sport_noun = {"run": "run", "ride": "ride", "swim": "swim", "hike": "hike"}.get(
            check.family, f"{check.family} session"
        )
        return {
            "code": f"long_{check.family}",
            "status": "on_track" if longest_h >= target else behind,
            "message": (
                f"Longest {sport_noun} in the last 8 weeks: {longest_h:.1f} h. For an event of about "
                f"{hours:.1f} h in this sport, a {noun} of roughly {target:g} h is a common target."
            ),
        }

    if check.kind == "weekly_climbing":
        elevation = race.get("elevation_m")
        if not isinstance(elevation, (int, float)) or elevation <= 0:
            return None
        weekly = []
        for w in range(4):
            end = today - timedelta(days=7 * w)
            acts = _activities(combined, end - timedelta(days=6), end, fams)
            weekly.append(sum(float(a.get("total_elevation_gain") or 0) for a in acts))
        best = max(weekly) if weekly else 0.0
        target = elevation * (check.share or 1.0)
        status = (
            "on_track" if best >= target else "behind" if phase in {"peak", "build"} else "info"
        )
        return {
            "code": "weekly_vert",
            "status": status,
            "message": (
                f"Biggest climbing week in the last 4 weeks: {best:.0f} m. A common goal is "
                f"to reach roughly the event's {elevation:.0f} m in a week before tapering."
            ),
        }

    if check.kind == "sport_frequency":
        recent = _activities(combined, today - timedelta(days=27), today, fams)
        per_week = len(recent) / 4.0
        floor = check.floor or 2.0
        return {
            "code": f"{check.family}_frequency",
            "status": "on_track" if per_week >= floor else behind,
            "message": (
                f"{noun[:1].upper() + noun[1:]}: {per_week:.1f} on average over the last 4 weeks; "
                f"about {floor:g} or more is typical when preparing for this event."
            ),
        }
    return None


def _taper_check(
    race: dict[str, Any], combined: list[dict[str, Any]], today: date, profile: sports.SportProfile
) -> Optional[dict[str, Any]]:
    fams: set[str] = set()
    for f in race.get("sports") or profile.families or ("run",):
        fams |= _check_families(f)
    recent = _activities(combined, today - timedelta(days=6), today, fams)
    before = _activities(combined, today - timedelta(days=34), today - timedelta(days=7), fams)
    recent_h = sum(float(a.get("moving_time") or 0) for a in recent) / 3600.0
    before_h = sum(float(a.get("moving_time") or 0) for a in before) / 3600.0 / 4.0
    if before_h <= 0:
        return None
    cut = 100.0 * (1 - recent_h / before_h)
    return {
        "code": "taper",
        "status": "on_track" if 20 <= cut <= 60 else "info",
        "message": (
            f"Last 7 days: {recent_h:.1f} h of goal-sport training vs {before_h:.1f} h/week before "
            f"({cut:.0f}% less). {profile.taper_note}"
        ),
    }


def _other_events(goals: GoalSet, main: Goal, today: date) -> list[dict[str, Any]]:
    out = []
    for g in goals.upcoming(today):
        if g is main or g.event.as_date() is None:
            continue
        days = g.days_to_event(today) or 0
        out.append(
            {
                "name": g.title(),
                "date": g.event.date,
                "days_away": days,
                "priority": g.priority,
                "before_main": (main.event.as_date() or date.max)
                >= (g.event.as_date() or date.max),
            }
        )
    return out


def build_race_readiness(
    goal: GoalInput,
    combined: list[dict[str, Any]],
    *,
    today: Optional[date] = None,
) -> Optional[dict[str, Any]]:
    today = today or date.today()
    goals = goals_for(goal, today=today)
    main = goals.focus_event(today)
    race = race_info(main, today=today)
    if not race or main is None:
        return None

    weeks = int(race["weeks_to_race"])
    phase = _phase(weeks)
    profile = main.sport_profile
    event_hours, hours_source = estimate_event_hours(race, combined)
    current_hours: Optional[float] = None
    if hours_source in {"your estimate", "your target time"}:
        no_target = {
            k: v for k, v in race.items() if k not in {"target_time", "athlete_expected_hours"}
        }
        estimate, source = estimate_event_hours(no_target, combined)
        current_hours = estimate if "recent sessions" in source else None
    checks: list[dict[str, Any]] = []
    for check in profile.readiness_checks:
        if (
            main.sports
            and check.family not in main.sports
            and not (check.family == "run" and "hike" in main.sports)
        ):
            continue
        if result := _run_check(check, race, combined, today, phase, event_hours):
            checks.append(result)
    if phase == "taper" and (taper := _taper_check(race, combined, today, profile)):
        checks.append(taper)

    return {
        **race,
        "phase": phase,
        "expected_hours": event_hours,
        "expected_hours_source": hours_source,
        "current_estimate_hours": current_hours,
        "checks": checks,
        "other_events": _other_events(goals, main, today),
    }
