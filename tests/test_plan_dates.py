from __future__ import annotations

from datetime import date
from typing import Any

import pytest
from trailtraining.llm.plan_dates import (
    apply_plan_calendar,
    calendar_prompt_lines,
    parse_plan_start,
    resolve_plan_calendar,
)
from trailtraining.util.errors import ConfigError

from tests._artifact_builders import make_training_plan_artifact

TODAY = date(2026, 12, 21)


def _combined(*dates: str) -> list[dict[str, Any]]:
    return [{"date": d, "sleep": None, "activities": []} for d in dates]


def test_plan_starts_tomorrow_even_when_data_is_stale() -> None:
    cal = resolve_plan_calendar(_combined("2026-12-10", "2026-12-14"), today=TODAY)

    assert cal.today == TODAY
    assert cal.plan_start == date(2026, 12, 22)
    assert cal.last_data_date == date(2026, 12, 14)
    assert cal.data_age_days == 7
    assert cal.is_stale
    msg = cal.stale_data_message()
    assert msg is not None and "2026-12-14" in msg and "7 days ago" in msg


def test_fresh_data_is_not_stale() -> None:
    cal = resolve_plan_calendar(_combined("2026-12-20", "2026-12-21"), today=TODAY)
    assert not cal.is_stale
    assert cal.stale_data_message() is None


def test_data_ahead_of_clock_moves_today_forward() -> None:
    # e.g. a different time zone: never start the plan before the latest data day
    cal = resolve_plan_calendar(_combined("2026-12-22"), today=TODAY)
    assert cal.today == date(2026, 12, 22)
    assert cal.plan_start == date(2026, 12, 23)


def test_explicit_plan_start_wins() -> None:
    cal = resolve_plan_calendar(_combined("2026-12-21"), today=TODAY, plan_start=TODAY)
    assert cal.plan_start == TODAY


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("today", TODAY),
        ("Tomorrow", date(2026, 12, 22)),
        ("2027-01-04", date(2027, 1, 4)),
    ],
)
def test_parse_plan_start(raw: str | None, expected: date | None) -> None:
    assert parse_plan_start(raw, today=TODAY) == expected


@pytest.mark.parametrize("raw", ["next monday", "2027-13-01", "2027-1-4"])
def test_parse_plan_start_rejects_bad_values(raw: str) -> None:
    with pytest.raises(ConfigError):
        parse_plan_start(raw, today=TODAY)


def test_apply_plan_calendar_realigns_dates_and_meta() -> None:
    plan = make_training_plan_artifact(plan_days=7)
    # Model produced dates starting in the past
    for i, day in enumerate(plan["plan"]["days"]):
        day["date"] = f"2026-12-{10 + i:02d}"
    cal = resolve_plan_calendar(_combined("2026-12-09"), today=TODAY)

    changed = apply_plan_calendar(plan, cal)

    assert changed
    assert plan["meta"]["today"] == "2026-12-21"
    assert plan["meta"]["plan_start"] == "2026-12-22"
    assert [d["date"] for d in plan["plan"]["days"]] == [f"2026-12-{22 + i}" for i in range(7)]


def test_apply_plan_calendar_keeps_matching_dates() -> None:
    plan = make_training_plan_artifact(plan_days=7)
    for i, day in enumerate(plan["plan"]["days"]):
        day["date"] = f"2026-12-{22 + i}"
    cal = resolve_plan_calendar(_combined("2026-12-21"), today=TODAY)

    assert apply_plan_calendar(plan, cal) is False


def test_apply_plan_calendar_orders_shuffled_days() -> None:
    plan = make_training_plan_artifact(plan_days=7)
    days = plan["plan"]["days"]
    for i, day in enumerate(days):
        day["date"] = f"2026-12-{22 + i}"
        day["title"] = f"T{i}"
    plan["plan"]["days"] = list(reversed(days))
    cal = resolve_plan_calendar(_combined("2026-12-21"), today=TODAY)

    apply_plan_calendar(plan, cal)

    assert [d["title"] for d in plan["plan"]["days"]] == [f"T{i}" for i in range(7)]


def test_prompt_lines_state_calendar_and_staleness() -> None:
    cal = resolve_plan_calendar(_combined("2026-12-14"), today=TODAY)
    text = "\n".join(calendar_prompt_lines(cal, plan_days=7))

    assert "Today's date: 2026-12-21" in text
    assert "Latest day with data: 2026-12-14 (7 day(s) before today)" in text
    assert "MUST start on 2026-12-22" in text
    assert "2026-12-28" in text
    assert "stale" in text


def test_coach_apply_calendar_adds_stale_data_note() -> None:
    from trailtraining.llm.coach import _apply_calendar

    plan = make_training_plan_artifact(plan_days=7)
    plan["data_notes"] = []
    cal = resolve_plan_calendar(_combined("2026-12-01"), today=TODAY)

    _apply_calendar(plan, cal)
    _apply_calendar(plan, cal)  # idempotent

    assert len([n for n in plan["data_notes"] if "2026-12-01" in n]) == 1


def test_training_plan_prompt_includes_calendar_section() -> None:
    from trailtraining.llm.coach_prompting import build_prompt_text

    cal = resolve_plan_calendar(_combined("2026-12-20", "2026-12-21"), today=TODAY)
    prompt = build_prompt_text(
        "training-plan",
        personal={},
        rollups=None,
        combined=_combined("2026-12-20", "2026-12-21"),
        deterministic_forecast=None,
        style="trailrunning",
        primary_goal="Trail 50k",
        lifestyle_notes="",
        max_chars=200_000,
        detail_days=14,
        plan_days=14,
        calendar=cal,
    )

    assert "## Calendar (authoritative)" in prompt
    assert "MUST start on 2026-12-22" in prompt
    assert "2027-01-04" in prompt  # last of 14 days
