"""Deterministic calendar for generated plans.

The model used to infer "today" from the last day in combined_summary.json, so a
plan generated from stale data started in the past. The calendar is now fixed
in code: "today" is the real date (or the latest data day if that is later, e.g.
across time zones), the plan starts the day after unless the user picks a
start date, and the generated days are re-aligned to consecutive dates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Optional

from trailtraining.util.dates import _as_date
from trailtraining.util.errors import ConfigError

log = logging.getLogger(__name__)

# Data older than this (in days) triggers a "your data is stale" warning.
STALE_DATA_DAYS = 2


@dataclass(frozen=True)
class PlanCalendar:
    today: date
    plan_start: date
    last_data_date: Optional[date]

    @property
    def data_age_days(self) -> Optional[int]:
        if self.last_data_date is None:
            return None
        return (self.today - self.last_data_date).days

    @property
    def is_stale(self) -> bool:
        age = self.data_age_days
        return age is not None and age >= STALE_DATA_DAYS

    def plan_dates(self, plan_days: int) -> list[date]:
        return [self.plan_start + timedelta(days=i) for i in range(max(0, plan_days))]

    def stale_data_message(self) -> Optional[str]:
        if not self.is_stale or self.last_data_date is None:
            return None
        return (
            f"Your latest synced data is from {self.last_data_date.isoformat()} "
            f"({self.data_age_days} days ago), so recent training and recovery are missing. "
            "Run `run-all-intervals` (or `run-all`) first for an up-to-date plan."
        )


def parse_plan_start(value: Optional[str], *, today: Optional[date] = None) -> Optional[date]:
    """Parse a user-supplied plan start: YYYY-MM-DD, 'today' or 'tomorrow'."""
    if value is None or not str(value).strip():
        return None
    raw = str(value).strip().lower()
    base = today or date.today()
    if raw == "today":
        return base
    if raw == "tomorrow":
        return base + timedelta(days=1)
    parsed = _as_date(raw)
    if parsed is None or len(raw) != 10:
        raise ConfigError(
            message=f"Invalid plan start date: {value!r}",
            hint="Use YYYY-MM-DD, 'today' or 'tomorrow'.",
        )
    return parsed


def last_data_date(combined: list[dict[str, Any]]) -> Optional[date]:
    dates = [d for day in combined if (d := _as_date(day.get("date"))) is not None]
    return max(dates) if dates else None


def resolve_plan_calendar(
    combined: list[dict[str, Any]],
    *,
    plan_start: Optional[date] = None,
    today: Optional[date] = None,
) -> PlanCalendar:
    latest = last_data_date(combined)
    effective_today = today or date.today()
    if latest is not None and latest > effective_today:
        effective_today = latest
    start = plan_start or (effective_today + timedelta(days=1))
    return PlanCalendar(today=effective_today, plan_start=start, last_data_date=latest)


def calendar_prompt_lines(calendar: PlanCalendar, *, plan_days: Optional[int] = None) -> list[str]:
    """Lines for the prompt so the model uses the same calendar as the code."""
    lines = ["## Calendar (authoritative)", f"Today's date: {calendar.today.isoformat()}"]
    if calendar.last_data_date is not None:
        age = calendar.data_age_days or 0
        freshness = "today" if age == 0 else f"{age} day(s) before today"
        lines.append(f"Latest day with data: {calendar.last_data_date.isoformat()} ({freshness}).")
        if calendar.is_stale:
            lines.append(
                "The data is stale: do not assume the athlete rested or trained in the "
                "missing days; mention the gap in data_notes and plan conservatively."
            )
    if plan_days:
        dates = calendar.plan_dates(plan_days)
        lines.append(
            f"The plan MUST start on {dates[0].isoformat()} and use the consecutive dates "
            f"{dates[0].isoformat()} .. {dates[-1].isoformat()} (one entry per date, in order). "
            f"Set meta.today = {calendar.today.isoformat()} and "
            f"meta.plan_start = {dates[0].isoformat()}."
        )
    lines.append("")
    return lines


def apply_plan_calendar(plan_obj: dict[str, Any], calendar: PlanCalendar) -> bool:
    """Force meta.today / meta.plan_start and consecutive day dates.

    Days keep their order (sorted by the model's dates when those parse). Returns
    True when any day had to be re-dated.
    """
    meta = plan_obj.get("meta")
    if not isinstance(meta, dict):
        meta = {}
        plan_obj["meta"] = meta
    meta["today"] = calendar.today.isoformat()
    meta["plan_start"] = calendar.plan_start.isoformat()

    plan = plan_obj.get("plan")
    days = plan.get("days") if isinstance(plan, dict) else None
    if not isinstance(days, list) or not days:
        return False

    indexed = list(enumerate(d for d in days if isinstance(d, dict)))

    def sort_key(item: tuple[int, dict[str, Any]]) -> tuple[int, str, int]:
        idx, day = item
        parsed = _as_date(day.get("date"))
        return (0, parsed.isoformat(), idx) if parsed else (1, "", idx)

    ordered = [day for _idx, day in sorted(indexed, key=sort_key)]
    changed = False
    for offset, day in enumerate(ordered):
        expected = (calendar.plan_start + timedelta(days=offset)).isoformat()
        if str(day.get("date"))[:10] != expected:
            changed = True
        day["date"] = expected

    if isinstance(plan, dict):
        plan["days"] = ordered
    if changed:
        log.warning(
            "Plan dates did not match the requested calendar; re-aligned to start on %s.",
            calendar.plan_start.isoformat(),
        )
    return changed
