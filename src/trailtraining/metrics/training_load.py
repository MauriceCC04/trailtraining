# src/trailtraining/metrics/training_load.py
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any, Optional

from trailtraining.util.dates import _as_date


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def activity_load_factor(activity: dict[str, Any]) -> float:
    """Legacy effort factor, used only for activities not scored by ``combine``.

    ``trailtraining.metrics.effort`` (applied when data is combined) stores a
    better, athlete-relative ``load_factor`` on each activity.
    """
    stored = activity.get("load_factor")
    if isinstance(stored, (int, float)) and not isinstance(stored, bool) and stored >= 0:
        return float(stored)

    avg = activity.get("average_heartrate")
    mx = activity.get("max_heartrate")

    if isinstance(avg, (int, float)) and isinstance(mx, (int, float)) and float(mx) > 0:
        r = float(avg) / float(mx)
        r = _clamp(r, 0.0, 1.0)
        return 0.5 + 2.0 * r

    return 1.0


def activity_training_load_hours(activity: dict[str, Any]) -> float:
    """Effort-hours for one activity (1.0 = one hour of easy aerobic effort).

    Uses the value stored by ``combine`` when present; otherwise falls back to
    moving time x the legacy factor (older combined_summary.json files).
    """
    stored = activity.get("training_load_hours")
    if isinstance(stored, (int, float)) and not isinstance(stored, bool) and stored >= 0:
        return float(stored)

    mv = activity.get("moving_time")
    if not isinstance(mv, (int, float)) or float(mv) <= 0:
        return 0.0

    moving_hours = float(mv) / 3600.0
    return moving_hours * float(activity_load_factor(activity))


def day_training_load_hours(day_obj: dict[str, Any]) -> float:
    acts = day_obj.get("activities") or []
    if not isinstance(acts, list):
        return 0.0
    total = 0.0
    for a in acts:
        if isinstance(a, dict):
            total += activity_training_load_hours(a)
    return total


@dataclass(frozen=True)
class LoadModelPoint:
    date: str
    load_h: float
    atl_load_h: float
    ctl_load_h: float
    tsb_load_h: float


def _exp_alpha(tau_days: float) -> float:
    if tau_days <= 0:
        raise ValueError("tau_days must be > 0")
    return 1.0 - math.exp(-1.0 / tau_days)


def _ewma_update(prev: float, x: float, tau_days: float) -> float:
    a = _exp_alpha(tau_days)
    return prev + a * (x - prev)


def build_daily_training_load_series(
    combined: list[dict[str, Any]],
    *,
    fill_missing_days: bool = True,
) -> list[tuple[str, float]]:
    """Return ``(iso_date, load_h)`` per calendar day, oldest first.

    ``combined_summary.json`` only has entries for days with sleep or activity
    data. Load models must step through *calendar* days, so by default every
    missing day between the first and last date is filled with zero load
    (no recorded training). Without this, a "7-day" window over sparse data
    would span weeks, and ATL would not decay on days off.

    Entries sharing a date are summed; entries without a parseable date are
    ignored.
    """
    loads: dict[date, float] = {}
    for day in combined:
        d = _as_date(day.get("date"))
        if d is None:
            continue
        loads[d] = loads.get(d, 0.0) + float(day_training_load_hours(day))

    if not loads:
        return []

    if not fill_missing_days:
        return [(d.isoformat(), loads[d]) for d in sorted(loads)]

    first, last = min(loads), max(loads)
    out: list[tuple[str, float]] = []
    current = first
    while current <= last:
        out.append((current.isoformat(), loads.get(current, 0.0)))
        current += timedelta(days=1)
    return out


def build_atl_ctl_tsb_series(
    combined: list[dict[str, Any]],
    *,
    tau_atl_days: float = 7.0,
    tau_ctl_days: float = 42.0,
) -> list[LoadModelPoint]:
    series = build_daily_training_load_series(combined)
    if not series:
        return []

    # Seed from first observed daily load to reduce startup bias.
    first_date, first_load = series[0]
    atl = first_load
    ctl = first_load

    out: list[LoadModelPoint] = [
        LoadModelPoint(
            date=first_date,
            load_h=round(first_load, 3),
            atl_load_h=round(atl, 3),
            ctl_load_h=round(ctl, 3),
            tsb_load_h=0.0,
        )
    ]

    for ds, load_h in series[1:]:
        atl = _ewma_update(atl, load_h, tau_atl_days)
        ctl = _ewma_update(ctl, load_h, tau_ctl_days)
        tsb = ctl - atl
        out.append(
            LoadModelPoint(
                date=ds,
                load_h=round(load_h, 3),
                atl_load_h=round(atl, 3),
                ctl_load_h=round(ctl, 3),
                tsb_load_h=round(tsb, 3),
            )
        )

    return out


def latest_atl_ctl_tsb(
    combined: list[dict[str, Any]],
    *,
    tau_atl_days: float = 7.0,
    tau_ctl_days: float = 42.0,
) -> Optional[dict[str, Any]]:
    series = build_atl_ctl_tsb_series(
        combined,
        tau_atl_days=tau_atl_days,
        tau_ctl_days=tau_ctl_days,
    )
    if not series:
        return None

    last = asdict(series[-1])
    last["tau_atl_days"] = tau_atl_days
    last["tau_ctl_days"] = tau_ctl_days
    last["metric"] = "training_load_hours"
    last["unit"] = "load_h"
    return last
