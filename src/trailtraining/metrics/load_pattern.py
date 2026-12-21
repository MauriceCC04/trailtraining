"""Hard / easy week pattern: what a normal training week looks like for this athlete.

The weekly cap used to be "last 7 days + x%". After a planned easy week that treats the
easy week as the athlete's level. Here completed calendar weeks (Mon-Sun) are split into
hard and easy ones, and the cap is based on hard weeks:

    reference = highest average of 3 consecutive hard weeks in the last 12 weeks,
                at most 15% above the average of the latest 3 hard weeks

Three weeks is one typical block: enough to smooth a single odd week, short enough to
follow current fitness. The 15% limit stops an old peak from setting today's cap.
Consecutive easy weeks lower the cap step by step. After a longer break it's 40% of the
reference, or the last-7-days rule if that is higher.
"""

from __future__ import annotations

import os
import re
import statistics
from collections.abc import Iterable
from datetime import date, timedelta
from typing import Any, Optional

from trailtraining.sports import activity_family
from trailtraining.util.dates import _as_date

HARD_WEEKS_AVERAGED = 3
LOOKBACK_WEEKS = 12
CYCLE_LOOKBACK_WEEKS = 20
HARD_SHARE = 0.7  # of the 75th-percentile week
OUTLIER_LIMIT = 1.25  # one huge week counts at most this x the median hard week
MAX_OVER_RECENT = 1.15
# Share of the reference allowed after N easy weeks in a row (0 = coming from a hard week).
EASY_WEEK_FACTORS = {0: 1.0, 1: 1.0, 2: 0.9, 3: 0.75, 4: 0.6}
LONG_BREAK_FACTOR = 0.4  # 5+ easy (or empty) weeks in a row
DEFAULT_CYCLE = (3, 1)  # for week-by-week targets when no cycle shows in the history
INJURY_LEVEL = 3
CYCLE_ENV = "TRAILTRAINING_TRAINING_CYCLE"


def parse_cycle(raw: Optional[str]) -> Optional[tuple[int, int]]:
    """ "3:1" -> (3, 1); anything else -> None."""
    m = re.fullmatch(r"\s*([1-6])\s*:\s*([1-2])\s*", raw or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def _weeks(
    combined: list[dict[str, Any]], *, today: Optional[date], families: set[str]
) -> list[dict[str, Any]]:
    by_week: dict[date, dict[str, Any]] = {}
    last_data: Optional[date] = None
    for day in combined:
        d = _as_date(day.get("date"))
        if d is None:
            continue
        last_data = d if last_data is None else max(last_data, d)
        for a in day.get("activities") or []:
            if not isinstance(a, dict):
                continue
            monday = d - timedelta(days=d.weekday())
            w = by_week.setdefault(
                monday,
                {"hours": 0.0, "km": 0.0, "climb_m": 0.0, "long_h": 0.0, "long_climb_m": 0.0},
            )
            hours = float(a.get("moving_time") or 0) / 3600.0
            w["hours"] += hours
            if families and activity_family(a) not in families:
                continue
            climb = float(a.get("total_elevation_gain") or 0)
            w["km"] += float(a.get("distance") or 0) / 1000.0
            w["climb_m"] += climb
            if hours > w["long_h"]:
                w["long_h"], w["long_climb_m"] = hours, climb
    if not by_week or last_data is None:
        return []
    # Only finished weeks. With today's date, a week ends once its Sunday has passed.
    ref = today - timedelta(days=1) if today is not None else last_data
    last_sunday = ref - timedelta(days=(ref.weekday() + 1) % 7)
    out = []
    monday = min(by_week)
    while monday + timedelta(days=6) <= last_sunday:
        w = by_week.get(monday) or {
            "hours": 0.0,
            "km": 0.0,
            "climb_m": 0.0,
            "long_h": 0.0,
            "long_climb_m": 0.0,
        }
        out.append({"week_start": monday.isoformat(), **w})
        monday += timedelta(days=7)
    return out[-CYCLE_LOOKBACK_WEEKS:]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _detect_cycle(flags: list[bool]) -> Optional[tuple[int, int]]:
    """Hard weeks per easy week, from completed blocks (hard run followed by an easy run)."""
    runs: list[tuple[bool, int]] = []
    for f in flags:
        if runs and runs[-1][0] == f:
            runs[-1] = (f, runs[-1][1] + 1)
        else:
            runs.append((f, 1))
    # The first run may have started before the window, so it isn't a complete block.
    blocks = [n for i, (hard, n) in enumerate(runs[:-1]) if hard and i > 0]
    # ...but it was at least this long, so it counts when it isn't shorter than the others.
    if blocks and runs[0][0] and runs[0][1] >= statistics.median(blocks):
        blocks.append(runs[0][1])
    if len(blocks) < 2:
        return None
    on = int(statistics.median(blocks) + 0.5)
    return (on, 1) if 1 <= on <= 5 else None


def _recent_injury(combined: list[dict[str, Any]]) -> bool:
    values = [(d.get("sleep") or {}).get("injury") for d in combined[-3:]]
    return any(isinstance(v, (int, float)) and v >= INJURY_LEVEL for v in values)


def build_load_pattern(
    combined: list[dict[str, Any]],
    *,
    today: Optional[date] = None,
    families: Optional[Iterable[str]] = None,
) -> Optional[dict[str, Any]]:
    """None when there isn't enough history (the last-7-days rule then applies)."""
    weeks = _weeks(combined, today=today, families=set(families or ()))
    recent = weeks[-LOOKBACK_WEEKS:]
    trained = sorted(w["hours"] for w in recent if w["hours"] > 0)
    if len(trained) < 4:
        return None
    threshold = HARD_SHARE * trained[min(len(trained) - 1, int(0.75 * len(trained)))]
    hard = [w for w in recent if w["hours"] >= threshold]
    n = HARD_WEEKS_AVERAGED
    if len(hard) < n:
        return None
    limit = OUTLIER_LIMIT * statistics.median(w["hours"] for w in hard)
    hours = [min(w["hours"], limit) for w in hard]
    latest = _mean(hours[-n:])
    best = max(_mean(hours[i : i + n]) for i in range(len(hours) - n + 1))
    reference = min(best, MAX_OVER_RECENT * latest)

    flags = [w["hours"] >= threshold for w in weeks]
    easy_in_a_row = next((i for i, f in enumerate(reversed(flags)) if f), len(flags))
    hard_in_a_row = next((i for i, f in enumerate(reversed(flags)) if not f), len(flags))
    easy = [w for w in recent if 0 < w["hours"] < threshold]

    setting = (os.getenv(CYCLE_ENV) or "").strip()
    no_cycle = setting.lower() in {"none", "off", "no"}
    # A setting that can't be read ("3 to 1") falls back to detection.
    from_setting = parse_cycle(setting)
    cycle = None if no_cycle else from_setting or _detect_cycle(flags)
    last = hard[-n:]
    return {
        "hard_week_hours": round(reference, 2),
        "hard_weeks_averaged": n,
        "hard_week_km": round(_mean([w["km"] for w in last]), 1),
        "hard_week_climb_m": round(_mean([w["climb_m"] for w in last])),
        "typical_long_h": round(_mean([w["long_h"] for w in last]), 2),
        "longest_session_h": round(max(w["long_h"] for w in last), 2),
        "longest_session_climb_m": round(
            max(last, key=lambda w: float(w["long_h"]))["long_climb_m"]
        ),
        "easy_week_hours": round(_mean([w["hours"] for w in easy[-n:]]), 2) if easy else None,
        "easy_weeks_in_a_row": easy_in_a_row,
        "hard_weeks_in_a_row": hard_in_a_row,
        "cycle": f"{cycle[0]}:{cycle[1]}" if cycle else None,
        "cycle_source": ("setting" if from_setting else "detected") if cycle else None,
        "cycle_off": no_cycle,
        "recent_injury": _recent_injury(combined),
        "weeks": [
            {
                "week_start": w["week_start"],
                "hours": round(w["hours"], 1),
                "km": round(w["km"]),
                "climb_m": round(w["climb_m"]),
                "type": "hard" if w["hours"] >= threshold else "easy",
            }
            for w in recent
        ],
    }


def extract_load_pattern(rollups: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    p = (rollups or {}).get("load_pattern")
    if isinstance(p, dict) and isinstance(p.get("hard_week_hours"), (int, float)):
        return p
    return None


def allowed_week_hours(
    *,
    last7_hours: Optional[float],
    pattern: Optional[dict[str, Any]],
    ramp_pct: float,
    restrict: bool = False,
) -> tuple[Optional[float], str]:
    """Most hours allowed in the plan's first week, and why.

    ``restrict`` (fatigued, high overreach risk) and a logged injury keep the stricter of
    the two rules; otherwise the pattern can only raise the cap, never lower it.
    """
    has_last7 = isinstance(last7_hours, (int, float)) and last7_hours > 0
    ramp = 1.0 + ramp_pct / 100.0
    simple = float(last7_hours) * ramp if has_last7 and last7_hours is not None else None
    simple_text = f"last 7 days ({last7_hours:.1f} h) +{ramp_pct:g}%" if simple else ""
    if pattern is None:
        return simple, simple_text

    easy = int(pattern.get("easy_weeks_in_a_row") or 0)
    factor = EASY_WEEK_FACTORS.get(easy)
    if factor is None:
        factor = LONG_BREAK_FACTOR
    if easy == 0:
        factor *= ramp
    hard = float(pattern["hard_week_hours"])
    by_pattern = hard * factor
    text = f"typical hard week {hard:.1f} h x {factor:.2f}"
    if easy:
        text += f" ({easy} easy week{'s' if easy > 1 else ''} just before)"
    if simple is None:
        return by_pattern, text
    if restrict or pattern.get("recent_injury"):
        return (simple, simple_text) if simple <= by_pattern else (by_pattern, text)
    return (by_pattern, text) if by_pattern >= simple else (simple, simple_text)


def week_targets(
    pattern: dict[str, Any],
    *,
    allowed_hours: Optional[float],
    weeks: int,
    budget_hours: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Suggested week-by-week volume following the athlete's cycle."""
    hard = float(pattern["hard_week_hours"])
    cycle = parse_cycle(pattern.get("cycle"))
    easy_run = int(pattern.get("easy_weeks_in_a_row") or 0)
    hard_run = int(pattern.get("hard_weeks_in_a_row") or 0)
    if cycle is None and not pattern.get("cycle_off"):
        cycle, hard_run = DEFAULT_CYCLE, 0  # still needs a recovery week in longer plans
    ceiling = min(hard * 1.05, budget_hours) if budget_hours else hard * 1.05
    easy_hours = min(float(pattern.get("easy_week_hours") or 0.5 * hard), 0.7 * ceiling)
    out: list[dict[str, Any]] = []
    prev_hard: Optional[float] = None
    for i in range(weeks):
        is_easy = cycle is not None and hard_run >= cycle[0]
        if is_easy:
            hours = min(easy_hours, 0.6 * prev_hard) if prev_hard else easy_hours
            easy_run += 1
            if easy_run >= (cycle[1] if cycle else 1):
                hard_run = 0
        else:
            hours = ceiling if prev_hard is None else min(ceiling, prev_hard * 1.1)
            if i == 0 and allowed_hours is not None:
                hours = min(hours, allowed_hours)
            prev_hard = hours
            hard_run += 1
            easy_run = 0
        if i == 0 and allowed_hours is not None:
            hours = min(hours, allowed_hours)
        share = hours / hard
        # Climbing returns a little slower than time: descents are what the legs lose first.
        out.append(
            {
                "week": i + 1,
                "type": "easy" if is_easy else "hard",
                "hours": round(hours, 1),
                "km": round(float(pattern.get("hard_week_km") or 0) * share),
                "climb_m": round(
                    float(pattern.get("hard_week_climb_m") or 0) * min(1.0, share**2), -1
                ),
                "long_h": round(float(pattern.get("typical_long_h") or 0) * min(1.0, share), 1),
            }
        )
    return out


def pattern_prompt_lines(
    rollups: Optional[dict[str, Any]],
    *,
    allowed_hours: Optional[float],
    plan_days: int,
    budget_hours: Optional[float] = None,
) -> list[str]:
    p = extract_load_pattern(rollups)
    if p is None:
        return []
    lines = [
        "## Training pattern (computed from finished weeks; authoritative for volume)",
        f"Typical hard week: {p['hard_week_hours']:g} h, {p['hard_week_km']:g} km, "
        f"{p['hard_week_climb_m']} m climbing; longest recent session "
        f"{p['longest_session_h']:g} h with {p['longest_session_climb_m']} m.",
    ]
    if p.get("easy_week_hours"):
        lines.append(f"Typical easy week: {p['easy_week_hours']:g} h.")
    if p.get("cycle"):
        lines.append(f"Cycle: {p['cycle']} (hard:easy weeks, {p.get('cycle_source')}).")
    easy = int(p.get("easy_weeks_in_a_row") or 0)
    long_break = easy not in EASY_WEEK_FACTORS
    lines.append(
        f"Just before this plan: a longer break ({easy} easy or empty weeks). Rebuild gradually "
        "from the week 1 target; the typical hard week is history, not current fitness."
        if long_break
        else f"Just before this plan: {easy} easy week(s). An easy week is recovery, not the "
        "athlete's level: don't anchor the plan to it."
        if easy
        else f"Just before this plan: {p.get('hard_weeks_in_a_row')} hard week(s) in a row."
    )
    targets = week_targets(
        p,
        allowed_hours=allowed_hours,
        weeks=max(1, plan_days // 7),
        budget_hours=budget_hours,
    )
    lines.append("Weekly targets (replace any generic build / recovery-week advice):")
    lines += [
        f"- Week {t['week']} ({t['type']}): about {t['hours']:g} h, ~{t['km']} km, "
        f"~{t['climb_m']:g} m climbing, long session ~{t['long_h']:g} h"
        for t in targets
    ]
    lines += [
        "Aim close to these unless readiness is fatigued, an injury is logged, or the event "
        "phase calls for a taper; if you go more than 15% lower, say why in the rationale. They "
        "already allow for the easy weeks just before, so those (or a low last 7 days) aren't a "
        "reason to go lower.",
        ("Build the long session up gradually again. " if long_break else "")
        + "Scale the long session and its climbing from the weekly targets above, not from the "
        "last 7 days alone. Respect the athlete's schedule constraints for where "
        "climbing can go.",
        "",
    ]
    return lines
