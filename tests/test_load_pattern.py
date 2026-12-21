"""Hard-week cap, cycle detection, wellness fetch range, recovery-gap warning, tentative goals."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest
from trailtraining.llm.constraints import (
    constraint_config_from_env,
    derive_effective_constraints,
    validate_training_plan,
)
from trailtraining.metrics.load_pattern import (
    allowed_week_hours,
    build_load_pattern,
    extract_load_pattern,
    parse_cycle,
    pattern_prompt_lines,
    week_targets,
)

MONDAY = date(2026, 12, 21)
ATHLETE = [8.2, 7.9, 8.5, 4.5, 8.6, 7.8, 8.1, 3.4, 9.0, 8.4, 2.9, 4.3]


def _history(hours: list[float], *, today: date = MONDAY) -> list[dict[str, Any]]:
    """One 2/5 + 3/5 split of each week's hours, ending the week before ``today``."""
    out = []
    first = today - timedelta(days=7 * len(hours))
    for i, h in enumerate(hours):
        for offset, share in ((1, 0.4), (5, 0.6)):
            d = first + timedelta(days=7 * i + offset)
            acts = [
                {
                    "sport_type": "Run",
                    "moving_time": h * share * 3600,
                    "distance": h * share * 9000,
                    "total_elevation_gain": h * share * 150,
                }
            ]
            out.append({"date": d.isoformat(), "sleep": None, "activities": acts if h else []})
    return out


def _pattern(hours: list[float], **kw: Any) -> dict[str, Any]:
    p = build_load_pattern(_history(hours), today=MONDAY, **kw)
    assert p is not None
    return p


def test_pattern_from_a_three_to_one_cycle() -> None:
    p = _pattern(ATHLETE)
    assert p["hard_week_hours"] == pytest.approx(8.5, abs=0.05)
    assert p["easy_weeks_in_a_row"] == 2
    assert p["cycle"] == "3:1" and p["cycle_source"] == "detected"
    assert [w["type"] for w in p["weeks"]].count("easy") == 4
    allowed, basis = allowed_week_hours(last7_hours=4.3, pattern=p, ramp_pct=5)
    assert allowed == pytest.approx(7.65, abs=0.05) and "2 easy weeks" in basis


def test_old_peak_and_single_big_week_are_limited() -> None:
    declining = _pattern([12, 12, 12, 9, 9, 9, 9, 9, 9])
    assert declining["hard_week_hours"] == pytest.approx(9 * 1.15, abs=0.01)
    spike = _pattern([4, 4, 4, 4, 4, 4, 12])
    assert spike["hard_week_hours"] < 4.5


def test_not_enough_history_uses_last_seven_days() -> None:
    assert build_load_pattern([], today=MONDAY) is None
    assert build_load_pattern(_history([5, 5, 5]), today=MONDAY) is None
    assert allowed_week_hours(last7_hours=4.0, pattern=None, ramp_pct=10)[0] == pytest.approx(4.4)
    assert allowed_week_hours(last7_hours=None, pattern=None, ramp_pct=10) == (None, "")


def test_running_week_is_not_counted() -> None:
    history = _history([5, 5, 5, 5, 5])
    history.append(
        {
            "date": MONDAY.isoformat(),
            "activities": [{"sport_type": "Run", "moving_time": 1800, "distance": 5000}, "junk"],
        }
    )
    p = build_load_pattern(history, today=MONDAY + timedelta(days=1))
    assert p is not None and p["easy_weeks_in_a_row"] == 0 and len(p["weeks"]) == 5


@pytest.mark.parametrize(("easy", "factor"), [(0, 1.1), (1, 1.0), (2, 0.9), (3, 0.75), (4, 0.6)])
def test_cap_steps_down_with_easy_weeks(easy: int, factor: float) -> None:
    pattern = {"hard_week_hours": 10.0, "easy_weeks_in_a_row": easy}
    allowed, _ = allowed_week_hours(last7_hours=2.0, pattern=pattern, ramp_pct=10)
    assert allowed == pytest.approx(10 * factor)


def test_long_break_fatigue_and_injury_stay_cautious() -> None:
    pattern = {"hard_week_hours": 10.0, "easy_weeks_in_a_row": 5}
    after_break = [
        allowed_week_hours(last7_hours=h, pattern=pattern, ramp_pct=10)[0] for h in (2.0, 5.0)
    ]
    assert after_break == pytest.approx([4.0, 5.5])
    pattern["easy_weeks_in_a_row"] = 1
    strict, _ = allowed_week_hours(last7_hours=4.0, pattern=pattern, ramp_pct=10, restrict=True)
    assert strict == pytest.approx(4.4)
    injured = {**pattern, "recent_injury": True}
    assert allowed_week_hours(last7_hours=4.0, pattern=injured, ramp_pct=10)[0] == pytest.approx(
        4.4
    )
    history = _history(ATHLETE)
    history[-1]["sleep"] = {"injury": 3}
    p = build_load_pattern(history, today=MONDAY)
    assert p is not None and p["recent_injury"] is True


def test_cycle_setting_and_week_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (
        parse_cycle("3:1") == (3, 1) and parse_cycle("often") is None and parse_cycle(None) is None
    )
    p = _pattern(ATHLETE)
    t = week_targets(p, allowed_hours=7.65, weeks=4, budget_hours=8)
    assert [w["type"] for w in t] == ["hard", "hard", "hard", "easy"]
    assert t[0]["hours"] <= 7.7 and max(w["hours"] for w in t) <= 8 and t[3]["hours"] < 5
    monkeypatch.setenv("TRAILTRAINING_TRAINING_CYCLE", "2:1")
    p2 = _pattern(ATHLETE)
    assert p2["cycle"] == "2:1" and p2["cycle_source"] == "setting"
    assert [w["type"] for w in week_targets(p2, allowed_hours=None, weeks=3)] == [
        "hard",
        "hard",
        "easy",
    ]
    after_two_hard = _pattern([*ATHLETE[:10]])
    assert week_targets(after_two_hard, allowed_hours=9, weeks=1)[0]["type"] == "easy"


def test_constraints_and_prompt_use_the_pattern() -> None:
    rollups: dict[str, Any] = {
        "windows": {"7": {"activities": {"total_moving_time_hours": 4.3}}},
        "load_pattern": _pattern(ATHLETE),
    }
    ctx = derive_effective_constraints(
        det_forecast=None, rollups=rollups, cfg=constraint_config_from_env()
    )
    assert ctx.allowed_week1_hours == pytest.approx(7.65, abs=0.05)
    assert "typical hard week" in ctx.allowed_basis
    text = "\n".join(
        pattern_prompt_lines(rollups, allowed_hours=ctx.allowed_week1_hours, plan_days=28)
    )
    assert "Week 4 (easy)" in text and "don't anchor the plan to it" in text
    assert extract_load_pattern({"load_pattern": {}}) is None

    def codes(hours_per_day: float) -> set[str]:
        days = [
            {
                "date": (MONDAY + timedelta(days=i)).isoformat(),
                "session_type": "easy",
                "is_rest_day": False,
                "is_hard_day": False,
                "duration_minutes": int(hours_per_day * 60),
            }
            for i in range(6)
        ]
        plan = {"meta": {}, "plan": {"days": days, "weekly_totals": {}}}
        found = validate_training_plan(plan, rollups, constraint_config_from_env())
        return {v["code"] for v in found}

    assert "MAX_RAMP_PCT" not in codes(1.2)  # 7.2 h: fine after easy weeks
    assert "MAX_RAMP_PCT" in codes(1.6)  # 9.6 h: above the cap


def test_wellness_fetch_covers_recent_days(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    from trailtraining.pipelines import intervals

    calls: list[tuple[str, str]] = []

    def fake(oldest: str, newest: str) -> list[dict[str, Any]]:
        calls.append((oldest, newest))
        return [{"id": newest, "sleepSecs": 28000, "restingHR": 50}]

    monkeypatch.setattr(intervals, "fetch_wellness", fake)
    rows = intervals.fetch_wellness_range("2023-01-01", "2026-12-21")
    assert calls[0][0] == "2023-01-01" and calls[-1][1] == "2026-12-21" and len(calls) == 9
    assert rows[-1]["calendarDate"] == "2026-12-21"
    for i in range(1, len(calls)):
        end, start = calls[i - 1][1], calls[i][0]
        assert date.fromisoformat(start) - date.fromisoformat(end) == timedelta(days=1)

    monkeypatch.delenv("TRAILTRAINING_WELLNESS_NEWEST", raising=False)
    monkeypatch.setenv("NEWEST", "2026-03-01")
    assert intervals._newest_date(None) == date.today().isoformat()
    assert "Ignoring NEWEST" in caplog.text
    monkeypatch.setenv("TRAILTRAINING_WELLNESS_NEWEST", "2020-03-01")
    assert intervals._newest_date(None) == "2020-03-01" and "stops sleep data" in caplog.text
    assert intervals._newest_date("2026-01-01") == "2026-01-01"

    assert "latest 2026-12-21" in intervals._summary(rows, "2026-12-21")
    assert "days old" in intervals._summary(rows, "2027-01-21")
    assert "no sleep" in intervals._summary([], "2027-01-21")


def test_status_warns_when_recovery_data_stops_and_not_after_easy_weeks() -> None:
    from trailtraining.analysis.render import render_status_text
    from trailtraining.analysis.status import build_status_report

    history = _history([8, 8, 8, 4, 8, 8, 8, 4, 8.5])
    history[3]["sleep"] = {"sleepTimeSeconds": 28000, "restingHeartRate": 50}
    report = build_status_report(history, today=MONDAY)
    codes = {f["code"] for f in report["flags"]}
    assert "recovery_data_stopped" in codes
    assert not codes & {"ramp", "load_spike"}  # back to normal after an easy week
    assert "Typical hard week" in render_status_text(report)
    never = build_status_report(_history([8, 8, 8, 4, 8]), today=MONDAY)
    assert "recovery_data_stopped" not in {f["code"] for f in never["flags"]}


def test_tentative_goal() -> None:
    from trailtraining.goal import Goal, GoalSet, describe_goal, parse_goal_text
    from trailtraining.llm.goal_brief import goal_brief_lines

    g = parse_goal_text(
        "21k trail race, 1500m, on July 15 2027, haven't signed up yet", today=MONDAY
    )
    assert g.event.tentative and "tentative" in g.summary()
    assert Goal.from_dict(g.to_dict()).event.tentative
    assert "(tentative)" in "\n".join(describe_goal(g, today=MONDAY))
    assert "date is tentative" in "\n".join(goal_brief_lines(GoalSet([g]), today=MONDAY))
    assert not parse_goal_text("21k trail race on July 15 2027", today=MONDAY).event.tentative


def test_outdated_forecast_is_rebuilt(tmp_path) -> None:
    import json
    import os

    from trailtraining.llm.coach_io import get_or_create_deterministic_forecast

    summary = tmp_path / "combined_summary.json"
    history = _history(ATHLETE)
    summary.write_text(json.dumps(history))
    first = get_or_create_deterministic_forecast(tmp_path, history)
    assert first is not None and first["result"]["inputs"]["recovery_capability_key"] == "load_only"
    saved = tmp_path / "readiness_and_risk_forecast.json"
    os.utime(summary, (1000, 1000))
    assert get_or_create_deterministic_forecast(tmp_path, history) == first  # still current

    # New data arrives (sleep for the same days): the old result must not be reused.
    last = date.fromisoformat(history[-1]["date"])
    for i in range(30):
        d = (last - timedelta(days=29 - i)).isoformat()
        row = next((x for x in history if x["date"] == d), None)
        if row is None:
            row = {"date": d, "activities": []}
            history.append(row)
        row["sleep"] = {"sleepTimeSeconds": 30000 + i, "restingHeartRate": 50 + i % 2}
    history.sort(key=lambda x: x["date"])
    summary.write_text(json.dumps(history))
    os.utime(saved, (1000, 1000))
    second = get_or_create_deterministic_forecast(tmp_path, history[-10:])
    assert second is not None
    assert second["result"]["inputs"]["recovery_capability_key"] != "load_only"
    assert json.loads(saved.read_text()) == second


def test_rough_finish_time_is_a_target_but_weekly_hours_are_not() -> None:
    from trailtraining.goal import parse_goal_text

    g = parse_goal_text("21k trail race July 15 2027, about 3 hours, 8.5 h/week", today=MONDAY)
    assert g.event.target_time == "about 3 hours" and g.weekly_hours == 8.5
    assert parse_goal_text("marathon, about 8 h per week", today=MONDAY).event.target_time == ""


def test_a_named_day_is_kept_when_the_ai_rounds_to_the_month() -> None:
    from trailtraining.goal import Event, Goal, _fill_gaps, parse_goal_text

    ai = Goal(event=Event(kind="race", date="2027-07-31", approximate_date=True))
    _fill_gaps(ai, parse_goal_text("21k trail race around July 15 2027", today=MONDAY))
    assert ai.event.date == "2027-07-15" and not ai.event.approximate_date
    month = Goal(event=Event(kind="race", date="2027-07-31", approximate_date=True))
    _fill_gaps(month, parse_goal_text("21k trail race in July 2027", today=MONDAY))
    assert month.event.date == "2027-07-31" and month.event.approximate_date


def test_week_in_progress_is_not_compared_or_counted() -> None:
    from trailtraining.analysis.render import render_status_text
    from trailtraining.analysis.status import build_status_report

    history = _history([6.0] * 9)
    for d in history:  # three sessions a week
        d["activities"] *= 2
    history.append({"date": MONDAY.isoformat(), "sleep": None, "activities": []})
    report = build_status_report(history, today=MONDAY)
    assert report["weeks"][-1]["in_progress"] and report["weeks"][-1]["ramp_pct"] is None
    assert report["current"]["consistency"]["weeks_with_3plus_sessions_of_last_8"] == 8
    text = render_status_text(report)
    assert "so far" in text and "-100%" not in text


def test_target_time_does_not_hide_the_current_estimate() -> None:
    from trailtraining.analysis.race import build_race_readiness

    goal = "21k trail race, 1500 m climbing, July 15 2027, about 3 hours"
    race = build_race_readiness(goal, _history([8.0] * 9), today=MONDAY)
    assert race is not None and race["expected_hours"] == 3
    assert race["current_estimate_hours"] and race["current_estimate_hours"] != 3
    plain = build_race_readiness("21k trail race July 15 2027", _history([8.0] * 9), today=MONDAY)
    assert plain is not None and plain["current_estimate_hours"] is None


def test_short_sessions_do_not_get_long_run_fueling() -> None:
    from trailtraining.nutrition.targets import session_fueling, targets_for_day

    def day(kind: str, minutes: int, hard: bool = False) -> dict[str, Any]:
        return {
            "date": "2026-12-25",
            "session_type": kind,
            "duration_minutes": minutes,
            "is_hard_day": hard,
        }

    easy = session_fueling(70, is_hard=False, is_rest=False)
    assert easy.during_carbs_g_per_h is None and "no fuel" in (easy.during_note or "")
    hard = session_fueling(65, is_hard=True, is_rest=False)
    assert hard.during_carbs_g_per_h is None and "Optional" in (hard.during_note or "")
    assert "optional" in (session_fueling(85, is_hard=False, is_rest=False).during_note or "")
    assert session_fueling(145, is_hard=False, is_rest=False).during_carbs_g_per_h == (30, 60)
    assert session_fueling(160, is_hard=False, is_rest=False).during_carbs_g_per_h == (60, 90)

    assert targets_for_day(day("intervals", 65, True), weight=None).band == "moderate"
    before_long = targets_for_day(day("easy", 55), weight=None, next_day=day("long", 145))
    assert before_long.band == "moderate" and before_long.notes
    assert targets_for_day(day("easy", 55), weight=None, next_day=day("long", 160)).band == "high"


@pytest.mark.parametrize(
    "prompt", ["race-fueling", "meal-plan", "recovery-status", "session-review"]
)
def test_reports_are_markdown_and_keep_the_saved_plan(prompt: str, tmp_path) -> None:
    import json

    from trailtraining.llm.coach_prompting import build_prompt_text
    from trailtraining.llm.prompt_extras import build_prompt_extras

    plan = {
        "plan": {
            "days": [
                {"date": "2026-12-20", "title": "Old run", "duration_minutes": 30},
                {
                    "date": "2026-12-26",
                    "title": "Long easy trail run",
                    "session_type": "long",
                    "duration_minutes": 145,
                    "terrain": "Trail; aim for about 600 m climbing",
                },
                {"date": "2026-12-28", "is_rest_day": True, "session_type": "rest"},
            ]
        }
    }
    (tmp_path / "coach_brief_training-plan.json").write_text(json.dumps(plan))
    history = _history(ATHLETE)

    def text(name: str) -> str:
        return build_prompt_text(
            name,
            {},
            {"windows": {"7": {"activities": {"total_moving_time_hours": 4.3}}}},
            history,
            None,
            style="trail",
            primary_goal="21k trail race",
            lifestyle_notes="",
            max_chars=0,
            detail_days=7,
            extra_sections=build_prompt_extras(name, history, tmp_path, goal="", today=MONDAY),
        )

    report = text(prompt)
    assert "Never output JSON" in report
    assert "Long easy trail run, 145 min; Trail; aim for about 600 m climbing" in report
    assert "2026-12-28: rest" in report and "Old run" not in report
    for plan_only in ("plan.days", "MUST satisfy", "MAX_RAMP_PCT", "MUST cite signal_ids"):
        assert plan_only not in report

    training = text("training-plan")
    assert "plan.days" in training and "MAX_RAMP_PCT" in training
    assert "Never output JSON" not in training and "Current training plan (fixed" not in training


def test_weeks_off_still_have_a_cap() -> None:
    pattern = _pattern([8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0])
    rollups: dict[str, Any] = {
        "windows": {"7": {"activities": {"total_moving_time_hours": 0.0}}},
        "load_pattern": pattern,
    }
    ctx = derive_effective_constraints(
        det_forecast=None, rollups=rollups, cfg=constraint_config_from_env()
    )
    assert ctx.allowed_week1_hours == pytest.approx(3.2)
    lines = "\n".join(pattern_prompt_lines(rollups, allowed_hours=3.2, plan_days=28))
    assert "longer break" in lines and "Week 1 (hard): about 3.2 h" in lines
    targets = week_targets(pattern, allowed_hours=3.2, weeks=4)
    assert targets[3]["type"] == "easy" and targets[3]["hours"] < targets[0]["hours"]
    day = {"date": "2026-12-22", "session_type": "easy", "duration_minutes": 400}
    plan = {"meta": {}, "plan": {"days": [day], "weekly_totals": {}}}
    found = validate_training_plan(plan, rollups, constraint_config_from_env())
    assert any(
        v["code"] == "MAX_RAMP_PCT" and "no training in the last 7 days" in v["message"]
        for v in found
    )


def test_longer_plans_get_a_recovery_week_without_a_detected_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steady = _pattern([5] * 12)
    assert steady["cycle"] is None
    targets = week_targets(steady, allowed_hours=5.5, weeks=4)
    assert [w["type"] for w in targets] == ["hard", "hard", "hard", "easy"]
    assert week_targets(steady, allowed_hours=5.5, weeks=1)[0]["type"] == "hard"
    small = week_targets(_pattern(ATHLETE), allowed_hours=8, weeks=4, budget_hours=3)
    assert max(w["hours"] for w in small) <= 3
    monkeypatch.setenv("TRAILTRAINING_TRAINING_CYCLE", "none")
    off = _pattern(ATHLETE)
    assert {w["type"] for w in week_targets(off, allowed_hours=8, weeks=5)} == {"hard"}
    monkeypatch.setenv("TRAILTRAINING_TRAINING_CYCLE", "three to one")
    assert _pattern(ATHLETE)["cycle_source"] == "detected"


def test_finished_week_with_rest_at_the_end_is_not_so_far() -> None:
    from trailtraining.analysis.status import build_status_report

    history = [d for d in _history([6.0] * 9) if d["date"] < "2026-12-19"]
    report = build_status_report(history, today=MONDAY)
    assert "in_progress" not in report["weeks"][-1]


def test_revision_keeps_the_weekly_targets() -> None:
    from trailtraining.llm.revise import _build_revise_prompt

    plan = {"meta": {"plan_days": 28}, "effective_constraints": {"allowed_week1_hours": 7.65}}
    kw: dict[str, Any] = {"style": "trail", "primary_goal": "21k trail", "lifestyle_notes": ""}
    text = _build_revise_prompt(plan, {}, rollups={"load_pattern": _pattern(ATHLETE)}, **kw)
    assert "Week 4 (easy)" in text and "Week 1 (hard): about 7.7 h" in text
    assert "## Training pattern" not in _build_revise_prompt(plan, {}, **kw)
