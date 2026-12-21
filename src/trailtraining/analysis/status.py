"""Training status: weekly trends, current state and flags, computed in code.

The AI coach only interprets this report; every number here is deterministic.
"""

from __future__ import annotations

import itertools
import statistics
from datetime import date, timedelta
from typing import Any, Optional

from trailtraining.analysis.labels import is_hard_session
from trailtraining.analysis.wellness import (
    mean_or_none,
    subjective_strain,
    wellness_value,
)
from trailtraining.metrics.training_load import (
    activity_training_load_hours,
    build_atl_ctl_tsb_series,
)
from trailtraining.util.dates import _as_date

WEEKS = 12

# Flag thresholds (rules of thumb, reported as guidance).
ACWR_HIGH = 1.5
ACWR_LOW = 0.8
MONOTONY_HIGH = 2.0
RAMP_HIGH_PCT = 15.0
RECOVERY_GAP_DAYS = 4
EASY_SHARE_LOW = 0.70
WEIGHT_DROP_PCT = 2.0


def _r(v: Optional[float], n: int = 1) -> Optional[float]:
    return round(v, n) if isinstance(v, (int, float)) else None


def _monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _days_by_date(combined: list[dict[str, Any]]) -> dict[date, dict[str, Any]]:
    out: dict[date, dict[str, Any]] = {}
    for day in combined:
        d = _as_date(day.get("date"))
        if d is not None:
            out[d] = day
    return out


def _acts(day: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    if not day:
        return []
    return [a for a in (day.get("activities") or []) if isinstance(a, dict)]


def _hours(a: dict[str, Any]) -> float:
    mv = a.get("moving_time")
    return float(mv) / 3600.0 if isinstance(mv, (int, float)) and mv > 0 else 0.0


def _zone_seconds(a: dict[str, Any]) -> dict[str, float]:
    """Seconds by intensity group: easy / moderate / hard / unknown."""
    zones = a.get("hr_zone_seconds")
    if isinstance(zones, dict) and sum(float(v or 0) for v in zones.values()) > 0:
        return {
            "easy": float(zones.get("recovery") or 0) + float(zones.get("easy") or 0),
            "moderate": float(zones.get("moderate") or 0),
            "hard": float(zones.get("hard") or 0),
            "unknown": 0.0,
        }
    secs = _hours(a) * 3600.0
    zone = a.get("intensity_zone")
    group = {"recovery": "easy", "easy": "easy", "moderate": "moderate", "hard": "hard"}.get(
        str(zone), "unknown"
    )
    out = {"easy": 0.0, "moderate": 0.0, "hard": 0.0, "unknown": 0.0}
    out[group] = secs
    return out


def intensity_distribution(activities: list[dict[str, Any]]) -> dict[str, Any]:
    totals = {"easy": 0.0, "moderate": 0.0, "hard": 0.0, "unknown": 0.0}
    for a in activities:
        for k, v in _zone_seconds(a).items():
            totals[k] += v
    total = sum(totals.values())
    known = total - totals["unknown"]
    return {
        "hours": {k: round(v / 3600.0, 2) for k, v in totals.items()},
        "share_of_known": (
            {k: round(totals[k] / known, 3) for k in ("easy", "moderate", "hard")}
            if known > 0
            else None
        ),
        "heart_rate_coverage": round(known / total, 3) if total > 0 else None,
    }


def _week_summary(
    start: date,
    days: dict[date, dict[str, Any]],
    ewma: dict[str, Any],
) -> dict[str, Any]:
    dates = [start + timedelta(days=i) for i in range(7)]
    acts = [a for d in dates for a in _acts(days.get(d))]
    daily_load = [sum(activity_training_load_hours(a) for a in _acts(days.get(d))) for d in dates]
    load = sum(daily_load)
    mean_daily = load / 7.0
    sd = statistics.pstdev(daily_load)
    monotony = mean_daily / sd if sd > 0 else None

    label_counts: dict[str, int] = {}
    for a in acts:
        label = str(a.get("session_label") or "unlabeled")
        label_counts[label] = label_counts.get(label, 0) + 1

    def wavg(key: str) -> Optional[float]:
        vals = [v for d in dates if (v := wellness_value(days.get(d) or {}, key)) is not None]
        return mean_or_none(vals)

    sleep_s = wavg("sleepTimeSeconds")
    subj = [v for d in dates if (v := subjective_strain(days.get(d) or {})) is not None]
    end = dates[-1].isoformat()
    point = ewma.get(end)

    return {
        "week_start": start.isoformat(),
        "load": round(load, 2),
        "hours": round(sum(_hours(a) for a in acts), 2),
        "distance_km": round(sum(float(a.get("distance") or 0) for a in acts) / 1000.0, 1),
        "elevation_m": round(sum(float(a.get("total_elevation_gain") or 0) for a in acts)),
        "sessions": len(acts),
        "hard_sessions": sum(1 for a in acts if is_hard_session(a)),
        "training_days": sum(1 for d in dates if _acts(days.get(d))),
        "longest_min": round(max((_hours(a) * 60 for a in acts), default=0.0)),
        "labels": label_counts,
        "intensity": intensity_distribution(acts)["share_of_known"],
        "monotony": _r(monotony, 2),
        "strain": _r(load * monotony, 1) if monotony is not None else None,
        "fitness_ctl": _r(point.ctl_load_h, 3) if point else None,
        "fatigue_atl": _r(point.atl_load_h, 3) if point else None,
        "form_tsb": _r(point.tsb_load_h, 3) if point else None,
        "sleep_h": _r(sleep_s / 3600.0, 2) if sleep_s is not None else None,
        "resting_hr": _r(wavg("restingHeartRate")),
        "hrv": _r(wavg("avgOvernightHrv")),
        "subjective_strain": _r(mean_or_none(subj), 2),
        "weight_kg": _r(wavg("weightKg"), 1),
    }


def form_label(ctl: Optional[float], tsb: Optional[float]) -> Optional[str]:
    if ctl is None or tsb is None or ctl <= 0:
        return None
    ratio = tsb / ctl
    if ratio > 0.10:
        return "fresh"
    if ratio >= -0.10:
        return "neutral"
    if ratio >= -0.30:
        return "productive fatigue"
    return "very tired"


def recovery_gap_message(combined: list[dict[str, Any]], as_of: date) -> Optional[str]:
    """Say so when sleep / resting HR used to arrive and then stopped."""
    last: Optional[date] = None
    for day in combined:
        sleep = day.get("sleep")
        if not isinstance(sleep, dict):
            continue
        if any(
            isinstance(sleep.get(k), (int, float)) and sleep[k] > 0
            for k in ("sleepTimeSeconds", "restingHeartRate", "avgOvernightHrv")
        ):
            d = _as_date(day.get("date"))
            last = d if d is not None and (last is None or d > last) else last
    if last is None or (as_of - last).days <= RECOVERY_GAP_DAYS:
        return None
    return (
        f"No sleep, resting HR or HRV since {last.isoformat()} ({(as_of - last).days} days), so "
        "readiness is based on training only. Run `trailtraining fetch-intervals` (or "
        "`fetch-garmin`) to see what arrives."
    )


def build_status_report(
    combined: list[dict[str, Any]],
    *,
    today: Optional[date] = None,
    plan: Optional[dict[str, Any]] = None,
    goal: Any = "",
    weeks: int = WEEKS,
) -> dict[str, Any]:
    from trailtraining.analysis.adherence import build_adherence
    from trailtraining.analysis.race import build_race_readiness
    from trailtraining.llm.plan_dates import resolve_plan_calendar

    days = _days_by_date(combined)
    calendar = resolve_plan_calendar(combined, today=today)
    as_of = calendar.last_data_date or calendar.today
    ewma = {p.date: p for p in build_atl_ctl_tsb_series(combined)}

    first_week = _monday(as_of) - timedelta(weeks=weeks - 1)
    week_rows = [_week_summary(first_week + timedelta(weeks=i), days, ewma) for i in range(weeks)]
    for prev, cur in itertools.pairwise(week_rows):
        cur["ramp_pct"] = (
            round(100.0 * (cur["load"] - prev["load"]) / prev["load"]) if prev["load"] > 0 else None
        )
    if week_rows:
        week_rows[0]["ramp_pct"] = None
    # A week that isn't over can't be compared with full ones.
    in_progress = (
        bool(week_rows) and as_of.weekday() < 6 and _monday(calendar.today) == _monday(as_of)
    )
    if in_progress:
        week_rows[-1]["ramp_pct"] = None
        week_rows[-1]["in_progress"] = True

    # Rolling windows ending on the latest data day.
    def window(n: int) -> list[date]:
        return [as_of - timedelta(days=i) for i in range(n)]

    acts_7 = [a for d in window(7) for a in _acts(days.get(d))]
    acts_28 = [a for d in window(28) for a in _acts(days.get(d))]
    load_7 = sum(activity_training_load_hours(a) for a in acts_7)
    load_28 = sum(activity_training_load_hours(a) for a in acts_28)
    acwr = load_7 / (load_28 / 4.0) if load_28 > 0 else None
    daily_7 = [sum(activity_training_load_hours(a) for a in _acts(days.get(d))) for d in window(7)]
    sd7 = statistics.pstdev(daily_7)
    monotony_7 = (load_7 / 7.0) / sd7 if sd7 > 0 else None

    latest = ewma.get(as_of.isoformat())
    week_ago = ewma.get((as_of - timedelta(days=7)).isoformat())
    ctl = latest.ctl_load_h if latest else None
    tsb = latest.tsb_load_h if latest else None

    # Count back from the current week; skip it if it is still in progress and short of 3.
    counted = week_rows
    if in_progress and week_rows[-1]["sessions"] < 3:
        counted = week_rows[:-1]
    consistent = [w for w in counted[-8:] if w["sessions"] >= 3]
    streak = 0
    for w in reversed(counted):
        if w["sessions"] < 3:
            break
        streak += 1

    def wmean(key: str, n: int, offset: int = 0) -> Optional[float]:
        vals = [
            v
            for d in [as_of - timedelta(days=offset + i) for i in range(n)]
            if (v := wellness_value(days.get(d) or {}, key)) is not None
        ]
        return mean_or_none(vals)

    weight_now = wmean("weightKg", 7)
    weight_before = wmean("weightKg", 7, offset=28)
    weight_change_pct = (
        100.0 * (weight_now - weight_before) / weight_before
        if weight_now is not None and weight_before
        else None
    )
    rhr_now, rhr_base = wmean("restingHeartRate", 7), wmean("restingHeartRate", 28, offset=7)
    sleep_now, sleep_base = wmean("sleepTimeSeconds", 7), wmean("sleepTimeSeconds", 28, offset=7)
    subj_3 = mean_or_none(
        [v for d in window(3) if (v := subjective_strain(days.get(d) or {})) is not None]
    )
    injury_3 = max(
        (v for d in window(3) if (v := wellness_value(days.get(d) or {}, "injury")) is not None),
        default=None,
    )
    dated_28 = [(d, a) for d in window(28) for a in _acts(days.get(d))]
    longest_pair = max(dated_28, key=lambda pair: _hours(pair[1]), default=None)
    dist_28 = intensity_distribution(acts_28)

    current = {
        "fitness_ctl": _r(ctl, 3),
        "fatigue_atl": _r(latest.atl_load_h, 3) if latest else None,
        "form_tsb": _r(tsb, 3),
        "form": form_label(ctl, tsb),
        "fitness_change_7d": (
            _r(ctl - week_ago.ctl_load_h, 3) if ctl is not None and week_ago else None
        ),
        "load_7d": round(load_7, 2),
        "load_28d_weekly_avg": round(load_28 / 4.0, 2),
        "acute_chronic_ratio": _r(acwr, 2),
        "monotony_7d": _r(monotony_7, 2),
        "strain_7d": _r(load_7 * monotony_7, 1) if monotony_7 is not None else None,
        "hours_7d": round(sum(_hours(a) for a in acts_7), 2),
        "elevation_7d_m": round(sum(float(a.get("total_elevation_gain") or 0) for a in acts_7)),
        "hard_sessions_7d": sum(1 for a in acts_7 if is_hard_session(a)),
        "intensity_28d": dist_28,
        "longest_28d": (
            {
                "date": longest_pair[0].isoformat(),
                "minutes": round(_hours(longest_pair[1]) * 60),
                "distance_km": round(float(longest_pair[1].get("distance") or 0) / 1000.0, 1),
                "label": longest_pair[1].get("session_label"),
            }
            if longest_pair
            else None
        ),
        "consistency": {
            "weeks_with_3plus_sessions_of_last_8": len(consistent),
            "streak_weeks": streak,
            "streak_reaches_window": bool(counted) and streak == len(counted),
        },
        "wellness": {
            "sleep_7d_h": _r(sleep_now / 3600.0, 2) if sleep_now else None,
            "sleep_baseline_h": _r(sleep_base / 3600.0, 2) if sleep_base else None,
            "resting_hr_7d": _r(rhr_now),
            "resting_hr_baseline": _r(rhr_base),
            "subjective_strain_3d": _r(subj_3, 2),
            "injury_3d_max": injury_3,
            "weight_kg": _r(weight_now, 1),
            "weight_change_4w_pct": _r(weight_change_pct, 1),
        },
    }

    from trailtraining.goal import goals_for
    from trailtraining.metrics.load_pattern import build_load_pattern

    families = set(goals_for(goal, today=calendar.today).families(calendar.today))
    if "run" in families:
        families.add("hike")
    pattern = build_load_pattern(combined, today=calendar.today, families=families)
    # Back to a normal hard week after an easy one isn't a spike.
    hours_7 = current.get("hours_7d")
    normal_week = (
        pattern is not None
        and isinstance(hours_7, (int, float))
        and hours_7 <= 1.1 * float(pattern["hard_week_hours"])
    )

    flags: list[dict[str, str]] = []

    def flag(level: str, code: str, message: str) -> None:
        flags.append({"level": level, "code": code, "message": message})

    if gap := recovery_gap_message(combined, as_of):
        flag("warn", "recovery_data_stopped", gap)
    if calendar.is_stale:
        flag("warn", "stale_data", calendar.stale_data_message() or "Data is out of date.")
    if acwr is not None and acwr > ACWR_HIGH and not normal_week:
        flag(
            "warn",
            "load_spike",
            f"Last 7 days' load is {acwr:.1f}x your 4-week average (above {ACWR_HIGH}); "
            "big jumps raise injury risk.",
        )
    elif acwr is not None and acwr < ACWR_LOW and load_28 > 0:
        easy_weeks = int(pattern["easy_weeks_in_a_row"]) if pattern else 0
        flag(
            "info",
            "load_drop",
            f"Last 7 days' load is {acwr:.1f}x your 4-week average"
            + (": expected after an easy week." if easy_weeks else "."),
        )
    if len(week_rows) >= 3 and not normal_week:
        ramps = [w.get("ramp_pct") for w in week_rows[-3:-1]]
        if all(isinstance(r, (int, float)) and r > RAMP_HIGH_PCT for r in ramps):
            flag(
                "warn",
                "ramp",
                f"Weekly load rose more than {RAMP_HIGH_PCT:.0f}% two weeks in a row.",
            )
    if monotony_7 is not None and monotony_7 > MONOTONY_HIGH:
        flag(
            "info",
            "monotony",
            f"Training monotony is {monotony_7:.1f} (above {MONOTONY_HIGH}): days are very "
            "similar; alternating harder and easier days helps recovery.",
        )
    share = dist_28["share_of_known"]
    coverage = dist_28["heart_rate_coverage"] or 0
    if share and coverage >= 0.6 and share["easy"] < EASY_SHARE_LOW:
        flag(
            "info",
            "intensity_mix",
            f"Only {share['easy'] * 100:.0f}% of the last 4 weeks was easy; endurance athletes "
            "usually keep about 75-80% easy.",
        )
    if injury_3 is not None and injury_3 >= 3:
        flag(
            "warn",
            "injury",
            "You logged a poor/injured status recently: consider rest or a check-up.",
        )
    if subj_3 is not None and subj_3 >= 2.0 / 3.0:
        flag("warn", "feeling_poor", "Your recent fatigue/soreness/stress ratings are high.")
    if (
        weight_change_pct is not None
        and weight_change_pct <= -WEIGHT_DROP_PCT
        and load_7 >= 0.8 * (load_28 / 4.0)
        and (
            (rhr_now is not None and rhr_base is not None and rhr_now > rhr_base + 2)
            or (sleep_now is not None and sleep_base is not None and sleep_now < sleep_base * 0.93)
        )
    ):
        flag(
            "warn",
            "under_fueling",
            f"Weight is down {abs(weight_change_pct):.1f}% in 4 weeks while training continues "
            "and recovery markers are worse. This can be a sign of under-fueling: worth checking "
            "with a sports dietitian or doctor.",
        )

    return {
        "today": calendar.today.isoformat(),
        "as_of": as_of.isoformat(),
        "unit": "effort-hours (1.0 = one hour of easy aerobic effort)",
        "current": current,
        "weeks": week_rows,
        "pattern": pattern,
        "flags": flags,
        # Today's session isn't missed until the day is over.
        "adherence": build_adherence(
            plan,
            combined,
            through=(
                as_of - timedelta(days=1)
                if as_of == calendar.today and not _acts(days.get(as_of))
                else as_of
            ),
        ),
        "race": build_race_readiness(goal, combined, today=calendar.today),
    }
