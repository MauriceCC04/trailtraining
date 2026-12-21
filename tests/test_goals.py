"""Goal-driven coaching: structured goals, sport data, goal brief, readiness, rubrics, CLI."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from typing import Any

import pytest
from trailtraining import goal as goal_mod
from trailtraining import sports
from trailtraining.goal import Event, Goal, GoalSet, Leg, parse_goal_text

TODAY = date(2026, 12, 21)


@pytest.fixture
def profile_home(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path / "TT"))
    monkeypatch.setenv("TRAILTRAINING_PROFILE", "me")
    monkeypatch.delenv("TRAILTRAINING_PRIMARY_GOAL", raising=False)
    monkeypatch.delenv("TRAILTRAINING_COACH_STYLE", raising=False)
    return tmp_path / "TT" / "me"


def _act(day: date, sport: str, minutes: float, km: float, gain: float = 0.0) -> dict[str, Any]:
    return {
        "id": f"{day}-{sport}-{minutes}",
        "sport_type": sport,
        "moving_time": minutes * 60,
        "distance": km * 1000,
        "total_elevation_gain": gain,
    }


def _combined(
    acts_by_offset: dict[int, list[dict[str, Any]]], days: int = 84
) -> list[dict[str, Any]]:
    out = []
    for i in range(days, 0, -1):
        d = TODAY - timedelta(days=i)
        out.append({"date": d.isoformat(), "sleep": None, "activities": acts_by_offset.get(i, [])})
    return out


def _weekly(
    pattern: list[tuple[int, str, float, float, float]], weeks: int = 12
) -> list[dict[str, Any]]:
    acts: dict[int, list[dict[str, Any]]] = {}
    for w in range(weeks):
        for dow, sport, minutes, km, gain in pattern:
            off = 7 * w + dow
            acts.setdefault(off, []).append(
                _act(TODAY - timedelta(days=off), sport, minutes, km, gain)
            )
    return _combined(acts)


# --- parsing ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "profile", "kind", "sports_", "checks"),
    [
        (
            "Gran fondo 160 km, 2500 m climbing, June 14 2027, mostly road bike, 8 h/week",
            "ride",
            "event",
            ["ride"],
            {"distance_km": 160.0, "elevation_m": 2500.0, "date": "2027-06-14"},
        ),
        (
            "Ironman 70.3 in June 2027, sub 5:30, 10 hours per week, experienced",
            "triathlon",
            "race",
            ["swim", "ride", "run"],
            {"date": "2027-06-30", "approximate_date": True, "target_time": "sub 5:30"},
        ),
        ("Sub 3:30 marathon on 2027-04-18", "run", "race", ["run"], {"distance_km": 42.2}),
        ("50k trail, 2500m on 2027-05-15", "trail", "race", ["run"], {"elevation_m": 2500.0}),
        ("1500m open water swim race August 2027", "swim", "race", ["swim"], {"distance_km": 1.5}),
        ("Hike the Camino in May 2027", "hike", "trip", ["hike"], {}),
        ("Get fitter and lose the winter slump, 4 days per week", "generic", "general", [], {}),
    ],
)
def test_parse_goal_text(text, profile, kind, sports_, checks) -> None:
    g = parse_goal_text(text, today=TODAY)
    assert g.profile == profile
    assert g.event.kind == kind
    assert g.sports == sports_
    for key, value in checks.items():
        assert getattr(g.event, key) == value


def test_parse_goal_details() -> None:
    tri = parse_goal_text("Ironman 70.3 in June 2027, 10 hours per week, experienced", today=TODAY)
    assert [(leg.sport, leg.distance_km) for leg in tri.event.legs] == [
        ("swim", 1.9),
        ("ride", 90.0),
        ("run", 21.1),
    ]
    assert tri.weekly_hours == 10 and tri.experience == "experienced"
    assert "swim 1.9 km / ride 90 km / run 21.1 km" in tri.summary()

    b = parse_goal_text("B race: local 10k on March 8 2027", today=TODAY)
    assert b.priority == "B" and b.event.distance_km == 10

    general = parse_goal_text("Get fitter, 4 days per week", today=TODAY)
    assert general.days_per_week == 4 and general.focus.startswith("Get fitter")

    past = parse_goal_text("21k trail race, 1500m elevation on September 15 2026", today=TODAY)
    assert past.event.date == "2026-09-15" and past.is_past(TODAY)

    century = parse_goal_text("First century ride in September", today=TODAY)
    assert century.event.name == "Century ride" and century.experience == "new"


def test_goal_round_trip_and_normalize() -> None:
    g = Goal(
        text="x",
        sports=["Cycling", "running", ""],
        event=Event(kind="weird", date="2027-02-30", distance_km=-5, legs=[Leg("bike", 40)]),
        priority="z",
        days_per_week=9,
        experience="pro",
    )
    goal_mod.normalize(g)
    assert g.sports == ["ride", "run"]
    assert g.priority == "A" and g.days_per_week is None and g.experience == ""
    assert g.event.date is None and g.event.distance_km is None
    assert g.event.kind == "general" and g.profile == "multisport"
    again = Goal.from_dict(json.loads(json.dumps(g.to_dict())))
    assert again.to_dict() == g.to_dict()


def test_goalset_main_focus_and_past() -> None:
    a = parse_goal_text("Gran fondo 160 km on 2027-06-14", today=TODAY)
    b = parse_goal_text("B race 10k on 2027-03-08", today=TODAY)
    general = parse_goal_text("get fitter", today=TODAY)
    old = parse_goal_text("marathon on 2026-04-01", today=TODAY)
    gs = GoalSet([general, b, a, old])
    assert [g.title() for g in gs.upcoming(TODAY)][:2] == ["10 km running race", "Gran fondo"]
    assert gs.main(TODAY) is general or gs.main(TODAY) is a  # both A; earliest dated first
    assert gs.main(TODAY) is a
    assert gs.focus_event(TODAY) is a
    assert gs.past(TODAY) == [old]
    assert gs.families(TODAY) == ["run", "ride"]
    only_general = GoalSet([general, b])
    assert only_general.main(TODAY) is general
    assert only_general.focus_event(TODAY) is b  # undated main -> next dated goal


# --- storage, resolution ---------------------------------------------------------------


def test_load_save_and_goals_for(profile_home, monkeypatch) -> None:
    assert not goal_mod.load_goals()
    monkeypatch.setenv("TRAILTRAINING_PRIMARY_GOAL", "Marathon on 2099-04-18")
    from_settings = goal_mod.load_goals()
    assert from_settings.source == "settings" and from_settings.goals[0].profile == "run"

    ride = parse_goal_text("Gran fondo 160 km on 2099-06-14", today=TODAY)
    path = goal_mod.save_goals([ride])
    assert path == profile_home / "goals.json"
    saved = goal_mod.load_goals()
    assert saved.source == "file" and saved.goals[0].profile == "ride"

    # The saved goal wins over the old settings text; its summary maps back to it.
    assert goal_mod.goals_for("").goals[0].profile == "ride"
    assert goal_mod.goals_for(ride.summary()).source == "file"
    # Any other text (e.g. --goal) is an override.
    override = goal_mod.goals_for("Olympic triathlon on 2099-07-01")
    assert override.source == "text" and override.goals[0].profile == "triathlon"

    style, line = goal_mod.resolve_style_and_goal()
    assert style == "ride" and "Gran fondo" in line
    assert goal_mod.resolve_style_and_goal("trailrunning")[0] == "trail"
    assert goal_mod.resolve_style_and_goal(None, "sprint triathlon on 2099-05-01")[0] == "triathlon"
    monkeypatch.setenv("TRAILTRAINING_COACH_STYLE", "swim")
    assert goal_mod.resolve_style_and_goal()[0] == "swim"


def test_broken_goals_file(profile_home) -> None:
    from trailtraining.util.errors import ConfigError

    profile_home.mkdir(parents=True)
    (profile_home / "goals.json").write_text("{not json")
    with pytest.raises(ConfigError):
        goal_mod.load_goals()
    assert not goal_mod.active_goals()  # never raises


def test_default_goal_line() -> None:
    assert goal_mod.default_goal_line("ride") == "to become a fitter, faster cyclist"
    assert "endurance athlete" in goal_mod.default_goal_line("generic")


def test_extract_goal_with_ai(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class Resp:
        output_text = json.dumps(
            {
                "sports": ["cycling"],
                "event": {
                    "kind": "event",
                    "name": "Maratona dles Dolomites",
                    "date": "2027-07-04",
                    "approximate_date": False,
                    "distance_km": 138,
                    "elevation_m": None,
                    "target_time": "",
                    "expected_hours": 7.5,
                    "legs": [],
                },
                "priority": "A",
                "focus": "finish strong",
                "weekly_hours": None,
                "days_per_week": 5,
                "experience": "intermediate",
                "notes": "weekdays on the trainer",
                "missing": ["How many hours a week can you train?"],
            }
        )

    def fake_call(client, kwargs, schema):
        captured.update(kwargs)
        return Resp()

    monkeypatch.setattr("trailtraining.llm.shared.call_with_schema", fake_call)
    g, questions = goal_mod.extract_goal_with_ai(
        "Maratona dles Dolomites July 4 2027, 4230 m climbing, 8 h/week",
        today=TODAY,
        client=object(),
        model="m",
    )
    assert captured["model"] == "m" and "2026-12-21" in captured["instructions"]
    assert g.profile == "ride" and g.sports == ["ride"]
    assert g.event.elevation_m == 4230  # filled in by the built-in reader
    assert g.weekly_hours == 8 and g.days_per_week == 5
    assert g.notes == "weekdays on the trainer" and g.event.expected_hours == 7.5
    assert questions == ["How many hours a week can you train?"]


# --- sports data ---------------------------------------------------------------------------


def test_sport_data_helpers() -> None:
    assert sports.family_of("GravelRide") == "ride" and sports.family_of("Nope") == "other"
    assert sports.profile_for_families(["swim", "ride", "run"]) == "triathlon"
    assert sports.profile_for_families(["run"], hint="mountain ultra") == "trail"
    assert sports.profile_for_families(["run", "ride"]) == "multisport"
    assert sports.profile_for_families(["row"]) == "row"
    assert sports.normalize_profile_id("trailrunning") == "trail"
    assert sports.normalize_profile_id("curling") == "generic"
    assert sports.sport_word("generic", "long", "ride") == "Long ride"
    assert sports.sport_word("generic", "intervals", "cycling") == "Interval ride"
    assert sports.sport_word("swim", "skills") == "Technique / drill swim"
    for p in sports.PROFILES.values():
        assert p.specificity_markers, p.id
        assert set(p.session_words) >= {"rest", "easy", "long", "intervals", "skills"}


def test_labels_follow_goal_sports() -> None:
    from trailtraining.analysis.labels import annotate_labels, label_activity

    ride = {"sport_type": "Ride", "moving_time": 3600, "intensity_hrr": 0.6}
    assert "cross" in label_activity(ride)["tags"]  # default goal: running
    assert "cross" not in label_activity(ride, ["ride"])["tags"]
    run = {"sport_type": "Run", "moving_time": 3600, "intensity_hrr": 0.6}
    assert "cross" in label_activity(run, ["ride"])["tags"]
    assert label_activity(run)["sport_family"] == "run"
    race = {"sport_type": "Ride", "moving_time": 7200, "workout_type": 11}
    assert label_activity(race, ["ride"])["session_label"] == "race"
    climb = {"sport_type": "Ride", "moving_time": 3 * 3600, "total_elevation_gain": 2000}
    assert "vert" in label_activity(climb, ["ride"])["tags"]
    from trailtraining.analysis.labels import is_hard_session

    long_ride = {"sport_type": "Ride", "moving_time": 3 * 3600, "session_label": "long"}
    long_run = {"sport_type": "Run", "moving_time": 3 * 3600, "session_label": "long"}
    assert not is_hard_session(long_ride) and is_hard_session(long_run)
    combined = [{"date": "2027-01-01", "activities": [dict(ride), "junk"]}]
    assert annotate_labels(combined, ["ride"]) == {"easy": 1}


# --- race readiness & duration --------------------------------------------------------------


def test_cycling_readiness_and_estimate() -> None:
    from trailtraining.analysis.race import build_race_readiness, estimate_event_hours

    combined = _weekly([(1, "Ride", 180, 75, 900), (3, "Ride", 60, 25, 200), (5, "Run", 40, 8, 0)])
    ride = parse_goal_text("Gran fondo 160 km, 2500 m climbing on 2027-03-14", today=TODAY)
    rr = build_race_readiness(ride, combined, today=TODAY)
    assert rr is not None and rr["phase"] == "build" and rr["name"] == "Gran fondo"
    codes = {c["code"]: c for c in rr["checks"]}
    assert set(codes) == {"long_ride", "weekly_vert"}
    assert codes["long_ride"]["status"] == "behind"  # 3 h vs ~5.5 h target
    assert "Longest ride" in codes["long_ride"]["message"]
    assert rr["expected_hours"] and 6 < rr["expected_hours"] < 9
    assert rr["expected_hours_source"] == "estimated from recent sessions"

    assert estimate_event_hours({"target_time": "sub 3:30"}, [])[0] == 3.5
    assert estimate_event_hours({"athlete_expected_hours": 6.0}, [])[1] == "your estimate"
    assert estimate_event_hours({"distance_km": 100, "sports": ["ride"]}, [])[0] == 4.0


def test_triathlon_and_run_readiness() -> None:
    from trailtraining.analysis.race import build_race_readiness, parse_race_goal

    combined = _weekly(
        [
            (1, "Swim", 45, 2.0, 0),
            (2, "Ride", 150, 60, 300),
            (4, "Run", 75, 14, 50),
            (6, "Swim", 40, 1.8, 0),
        ]
    )
    tri = parse_goal_text("Ironman 70.3 on 2027-02-01", today=TODAY)
    rr = build_race_readiness(tri, combined, today=TODAY)
    assert rr is not None
    codes = {c["code"]: c["status"] for c in rr["checks"]}
    assert set(codes) == {"long_ride", "long_run", "swim_frequency"}
    assert codes["swim_frequency"] == "on_track"
    assert rr["expected_hours"] and 4 < rr["expected_hours"] < 8

    marathon = parse_race_goal("Marathon on 2027-01-03", today=TODAY)
    assert marathon["distance_km"] == 42.2 and marathon["weeks_to_race"] == 1
    taper = build_race_readiness("Marathon on 2027-01-03", combined, today=TODAY)
    assert taper is not None and taper["phase"] == "taper"
    assert any(c["code"] == "taper" for c in taper["checks"])
    assert {c["code"] for c in taper["checks"]} >= {"long_run", "run_frequency"}
    assert build_race_readiness("get fitter", combined, today=TODAY) is None
    assert parse_race_goal("", today=TODAY) == {}
    assert parse_race_goal("a 30 km run some day", today=TODAY) == {"distance_km": 30.0}


def test_other_events_in_readiness() -> None:
    from trailtraining.analysis.race import build_race_readiness

    a = parse_goal_text("Gran fondo 160 km on 2027-06-14", today=TODAY)
    b = parse_goal_text("B race 10k on 2027-03-08", today=TODAY)
    rr = build_race_readiness(GoalSet([a, b]), _weekly([(1, "Ride", 60, 25, 0)]), today=TODAY)
    assert rr is not None and rr["name"] == "Gran fondo"
    assert rr["other_events"] == [
        {
            "name": "10 km running race",
            "date": "2027-03-08",
            "days_away": 77,
            "priority": "B",
            "before_main": True,
        }
    ]


def test_swim_fueling_note() -> None:
    from trailtraining.nutrition.targets import build_nutrition_targets

    tri = parse_goal_text("Olympic triathlon on 2027-02-01", today=TODAY)
    combined = _weekly([(1, "Swim", 45, 2.0, 0), (2, "Ride", 90, 36, 0), (4, "Run", 50, 10, 0)])
    t = build_nutrition_targets(None, combined, goal=tri, today=TODAY, env={})
    rf = t["race_fueling"]
    assert rf["name"] == "Olympic triathlon" and rf["sports"] == ["swim", "ride", "run"]
    assert any("can't eat while swimming" in n for n in rf["notes"])
    assert rf["expected_hours"] is not None


# --- goal brief, prompts, rubrics -------------------------------------------------------------


def test_goal_brief_lines() -> None:
    from trailtraining.llm.goal_brief import goal_brief_lines, sport_mix

    combined = _weekly([(1, "Run", 60, 10, 0), (3, "Ride", 120, 50, 0)])
    assert sport_mix(combined, today=TODAY)[0][0] == "ride"
    a = parse_goal_text(
        "Gran fondo 160 km, 2500 m on 2027-06-14, 8 h/week, 5 days per week", today=TODAY
    )
    a.notes = "weekdays indoor"
    b = parse_goal_text("B race 10k on 2026-12-25", today=TODAY)
    c = Goal(
        text="club TT",
        sports=["ride"],
        priority="C",
        event=Event(kind="race", name="club TT", date="2027-05-01"),
    )
    lines = "\n".join(
        goal_brief_lines(GoalSet([a, b, goal_mod.normalize(c)]), combined=combined, today=TODAY)
    )
    assert "Main goal: [A] Gran fondo" in lines
    assert "Training phase: BASE" in lines
    assert "Time budget: ~8 h/week, 5 training days/week" in lines
    assert "Athlete notes: weekdays indoor" in lines
    assert "Expected event duration" in lines
    assert "Share in the goal's sports: 67%" in lines
    assert "[B] 10 km running race" in lines and "falls inside this plan (day 5)" in lines
    assert "different sport" in lines
    assert "[C] club TT" in lines and "train through it" in lines

    soon = parse_goal_text("Marathon on 2026-12-24", today=TODAY)
    assert "falls inside this 7-day plan (day 4)" in "\n".join(
        goal_brief_lines(GoalSet([soon]), today=TODAY)
    )
    general = "\n".join(goal_brief_lines(GoalSet([parse_goal_text("get fitter")]), today=TODAY))
    assert "general fitness; no taper" in general
    none = "\n".join(goal_brief_lines(GoalSet([]), combined=combined, today=TODAY))
    assert "No goal set" in none and "Recent sport mix" in none
    past = parse_goal_text("marathon on 2026-04-01", today=TODAY)
    assert "is over" in "\n".join(goal_brief_lines(GoalSet([past]), today=TODAY))
    run_heavy = "\n".join(
        goal_brief_lines(GoalSet([a]), combined=_weekly([(1, "Run", 90, 15, 0)]), today=TODAY)
    )
    assert "Most recent training is in other sports" in run_heavy


def test_prompt_extras_include_goal_brief(profile_home) -> None:
    from trailtraining.llm.prompt_extras import build_prompt_extras

    goal_mod.save_goals([parse_goal_text("Gran fondo 160 km on 2027-06-14", today=TODAY)])
    combined = _weekly([(1, "Ride", 120, 50, 400)])
    lines = build_prompt_extras("training-plan", combined, profile_home, goal="", today=TODAY)
    text = "\n".join(lines)
    assert text.startswith("## Goal brief") and "## Training status" in text
    assert build_prompt_extras("unknown", combined, profile_home, goal="", today=TODAY) == []


def test_presets_are_sport_neutral() -> None:
    from trailtraining.llm import presets, prompts

    assert "trail running" not in prompts.SYSTEM_PROMPT.split("THE GOAL")[0]
    ride = presets.get_system_prompt("ride")
    assert "SPORT NOTES - Cycling" in ride and "cyclist" in ride
    assert "SPORT NOTES - Triathlon" in presets.get_system_prompt("triathlon")
    assert "SPORT NOTES - Trail running" in presets.get_system_prompt("trailrunning")
    assert "No single sport" in presets.get_system_prompt("unknown")
    task = presets.get_task_prompt("training-plan", "ride", plan_days=14)
    assert "14-day" in task and "Multi-week plan structure" in task and "sweet-spot" in task
    assert "names its sport" in presets.get_task_prompt("training-plan", "swim")
    with pytest.raises(KeyError):
        presets.get_task_prompt("nope", "ride")


def test_rubrics_follow_sport_and_goal() -> None:
    from trailtraining.llm.rubrics import (
        default_primary_goal_for_style,
        get_default_rubrics,
        render_rubric_batch_for_prompt,
        render_rubrics_for_prompt,
    )

    def ids(style: str) -> set[str]:
        return {m.marker_id for r in get_default_rubrics(style) for m in r.markers}

    assert "trail_specificity" in ids("trailrunning")
    assert "ride_specificity" in ids("ride") and "trail_specificity" not in ids("ride")
    assert {
        "discipline_balance",
        "discipline_distribution",
        "cross_discipline_load_awareness",
    } <= ids("triathlon")
    assert "time_budget_fit" in ids("generic")
    rr = get_default_rubrics("ride", "Gran fondo 160 km")
    goal_spec = next(m for m in rr[0].markers if m.marker_id == "goal_specificity")
    assert "Gran fondo 160 km" in goal_spec.description
    text = render_rubrics_for_prompt(style="ride", primary_goal="Gran fondo")
    assert "Style: ride (Cycling)" in text and "What the goal demands" in text
    batch = render_rubric_batch_for_prompt(["goal_alignment", "missing"], style="swim")
    assert "swim_specificity" in batch and "plan_coherence" not in batch
    assert default_primary_goal_for_style("trailrunning") == "to become a faster trail runner"
    assert default_primary_goal_for_style("ride") == "to become a fitter, faster cyclist"


def test_soft_eval_examples_adapt_to_sport() -> None:
    from trailtraining.llm.soft_eval import _few_shot_examples_for_batch

    ride = "\n".join(_few_shot_examples_for_batch(["goal_alignment"], style="ride"))
    assert '"ride_specificity"' in ride and '"trail_specificity"' not in ride
    assert "apply the same scoring logic" in ride
    trail = "\n".join(_few_shot_examples_for_batch(["goal_alignment"], style="trailrunning"))
    assert '"trail_specificity"' in trail


def test_guardrails_and_calendar_use_the_sport() -> None:
    from trailtraining.ics_export import _session_type_to_category
    from trailtraining.llm.guardrails import _canonicalize_day

    day: dict[str, Any] = {
        "session_type": "long",
        "sport": "ride",
        "duration_minutes": 180,
        "terrain": "",
    }
    _canonicalize_day(day)
    assert day["title"] == "Long ride" and day["terrain"] == "road"
    assert day["workout"].startswith("180 min long ride")
    swim = {"session_type": "skills", "sport": "swim", "duration_minutes": 0}
    _canonicalize_day(swim)
    assert swim["title"] == "Technique / drill swim" and swim["duration_minutes"] == 20
    old = {"session_type": "long", "duration_minutes": 90}
    _canonicalize_day(old)
    assert old["title"] == "Long run" and old["terrain"] == "trail"  # older plans unchanged
    rest = {"session_type": "rest", "is_rest_day": True, "sport": "ride"}
    _canonicalize_day(rest)
    assert rest["sport"] == "rest"
    assert _session_type_to_category("long", "ride") == "LONG RIDE"
    assert _session_type_to_category("long") == "LONG RUN"
    assert _session_type_to_category("skills") == "TECHNIQUE"


def test_plan_day_contract_accepts_sport() -> None:
    from trailtraining.contracts import PlanDay

    d = PlanDay.model_validate(
        {
            "date": "2027-01-01",
            "title": "Long ride",
            "session_type": "long",
            "sport": "ride",
            "is_rest_day": False,
            "is_hard_day": False,
            "duration_minutes": 180,
            "target_intensity": "Z2",
            "terrain": "rolling road",
            "workout": "3 h endurance ride",
            "purpose": "endurance",
        }
    )
    assert d.sport == "ride"


# --- CLI ------------------------------------------------------------------------------------


def _answers(*values: str):
    it = iter(values)
    return lambda _prompt="": next(it)


def test_goal_set_add_show_remove_clear(profile_home, capsys) -> None:
    from trailtraining.commands import goal_commands as gc

    def run(action: str, **kw: Any) -> str:
        ns = argparse.Namespace(
            goal_action=action, text=None, priority=None, no_ai=True, yes=True, number=None
        )
        for k, v in kw.items():
            setattr(ns, k, v)
        gc.cmd_goal(ns)
        return str(capsys.readouterr().out)

    assert "No goal set" in run("show")
    out = run("set", text=["Gran fondo 160 km, 2500 m climbing on 2027-06-14"])
    assert "coach profile: Cycling" in out and "Saved to" in out
    run("add", text=["10k on 2027-03-08"], priority="b")
    shown = run("show")
    assert "1. [A] Gran fondo  <- main goal" in shown and "2. [B] 10 km running race" in shown
    assert "Removed: 10 km running race" in run("remove", number=2)
    with pytest.raises(SystemExit):
        run("remove", number=5)
    assert "backup kept" in run("clear")
    assert (profile_home / "goals.json.bak").exists()
    assert "No saved goals" in run("clear")
    assert "Nothing to remove" in run("remove", number=1)


def test_goal_set_interactive_confirm_and_ai(profile_home, monkeypatch, capsys) -> None:
    from trailtraining.commands.goal_commands import set_or_add_goal
    from trailtraining.util.errors import ConfigError

    calls: list[str] = []

    def fake_extract(text, *, today=None, client=None, model=None):
        calls.append(text)
        g = parse_goal_text(text, today=today)
        return g, (["How many hours a week?"] if len(calls) == 1 else [])

    monkeypatch.setattr("trailtraining.goal.extract_goal_with_ai", fake_extract)
    path = set_or_add_goal(
        "Marathon on 2027-04-18",
        add=False,
        priority=None,
        use_ai=True,
        assume_yes=False,
        interactive=True,
        input_fn=_answers("6 h/week", "e", "Sub 3:30 marathon on 2027-04-18", "y"),
        today=TODAY,
    )
    assert path is not None
    assert calls[1].endswith("How many hours a week? 6 h/week")
    saved = goal_mod.load_goals()
    assert saved.goals[0].event.target_time == "sub 3:30"
    assert "Save it?" not in capsys.readouterr().out  # prompts go through input_fn

    assert (
        set_or_add_goal(
            "x",
            add=False,
            priority=None,
            use_ai=False,
            assume_yes=False,
            interactive=True,
            input_fn=_answers("n"),
            today=TODAY,
        )
        is None
    )
    with pytest.raises(ConfigError):
        set_or_add_goal(
            "x", add=False, priority=None, use_ai=False, assume_yes=False, interactive=False
        )
    with pytest.raises(ConfigError):
        set_or_add_goal(
            "", add=False, priority=None, use_ai=False, assume_yes=True, interactive=False
        )


def test_goal_set_falls_back_without_ai(profile_home, monkeypatch, capsys) -> None:
    from trailtraining.commands.goal_commands import set_or_add_goal

    def boom(*a, **k):
        raise RuntimeError("no key")

    monkeypatch.setattr("trailtraining.goal.extract_goal_with_ai", boom)
    monkeypatch.setenv("TRAILTRAINING_PRIMARY_GOAL", "old text")
    set_or_add_goal(
        "Olympic triathlon on 2027-07-01", add=True, priority=None, use_ai=True, assume_yes=True
    )
    out = capsys.readouterr().out
    assert "built-in reader" in out and "replaces TRAILTRAINING_PRIMARY_GOAL" in out
    # --add keeps the settings goal as part of the new file.
    assert [g.text for g in goal_mod.load_goals().goals] == [
        "old text",
        "Olympic triathlon on 2027-07-01",
    ]


def test_doctor_goal_checks(profile_home, monkeypatch, capsys) -> None:
    from trailtraining.doctor import _check_goals, _Report

    def lines() -> str:
        _check_goals(_Report())
        return str(capsys.readouterr().out)

    assert "No goal set" in lines()
    monkeypatch.setenv("TRAILTRAINING_PRIMARY_GOAL", "marathon on 2020-04-01")
    assert "All goals are in the past" in lines()
    monkeypatch.setenv("TRAILTRAINING_PRIMARY_GOAL", "marathon on 2099-04-01")
    assert "Goal read from free text" in lines()
    goal_mod.save_goals(
        [parse_goal_text("Gran fondo on 2099-06-14"), parse_goal_text("B race 10k on 2099-03-01")]
    )
    out = lines()
    assert "Cycling" in out and "1 more" in out


def test_parser_has_goal_and_style_choices() -> None:
    from trailtraining.commands.parser import build_parser

    parser = build_parser()
    ns = parser.parse_args(["goal", "add", "B", "race", "--priority", "B", "--no-ai"])
    assert ns.goal_action == "add" and ns.text == ["B", "race"] and ns.no_ai
    assert parser.parse_args(["coach", "--style", "ride"]).style == "ride"
    assert parser.parse_args(["coach", "--style", "trailrunning"]).style == "trailrunning"
    assert parser.parse_args(["goal"]).goal_action is None
