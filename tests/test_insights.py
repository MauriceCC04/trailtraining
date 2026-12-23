from __future__ import annotations

import json
import os
import stat
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
import requests

TODAY = date(2026, 12, 21)


def _run_act(
    d: date,
    minutes: int = 60,
    hr: float | None = 140,
    peak: float | None = 155,
    gain: float = 50,
    km: float = 10,
    sport: str = "Run",
    **extra: Any,
) -> dict[str, Any]:
    a: dict[str, Any] = {
        "id": int(d.strftime("%Y%m%d")) * 10 + len(extra),
        "start_date": f"{d}T07:00:00Z",
        "sport_type": sport,
        "moving_time": minutes * 60,
        "distance": km * 1000,
        "total_elevation_gain": gain,
    }
    if hr is not None:
        a["average_heartrate"] = hr
        a["max_heartrate"] = peak
    a.update(extra)
    return a


def _combined(days: int = 84, *, end: date = TODAY - timedelta(days=1)) -> list[dict[str, Any]]:
    out = []
    for i in range(days):
        d = end - timedelta(days=days - 1 - i)
        acts = []
        if d.weekday() in (1, 3):
            acts.append(_run_act(d))
        if d.weekday() == 5:
            acts.append(_run_act(d, minutes=110, km=18, gain=600))
        out.append(
            {
                "date": d.isoformat(),
                "sleep": {"sleepTimeSeconds": 27000, "restingHeartRate": 48, "weightKg": 70.0},
                "activities": acts,
            }
        )
    return out


def _annotated(combined: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from trailtraining.analysis.labels import annotate_labels
    from trailtraining.metrics.effort import annotate_combined

    annotate_combined(
        combined, env={"TRAILTRAINING_MAX_HR": "190", "TRAILTRAINING_RESTING_HR": "48"}
    )
    annotate_labels(combined)
    return combined


def _plan(start: date, days: int = 7) -> dict[str, Any]:
    from tests._artifact_builders import make_training_plan_artifact

    plan = make_training_plan_artifact(plan_days=days)
    for i, day in enumerate(plan["plan"]["days"]):
        day["date"] = (start + timedelta(days=i)).isoformat()
    return plan


# --- labels & wellness ---------------------------------------------------------


@pytest.mark.parametrize(
    ("activity", "label", "tags"),
    [
        ({"sport_type": "Run", "moving_time": 2700, "intensity_hrr": 0.6}, "easy", []),
        ({"sport_type": "Run", "moving_time": 2700, "intensity_hrr": 0.45}, "recovery", []),
        ({"sport_type": "Run", "moving_time": 6000, "intensity_hrr": 0.6}, "long", []),
        ({"sport_type": "Run", "moving_time": 2700, "intensity_hrr": 0.86}, "tempo", []),
        ({"sport_type": "Run", "moving_time": 2700, "intensity_hrr": 0.77}, "steady", []),
        ({"sport_type": "Run", "moving_time": 3600, "workout_type": 1}, "race", ["race"]),
        (
            {
                "sport_type": "Run",
                "moving_time": 3000,
                "intensity_hrr": 0.7,
                "hr_zone_seconds": {"easy": 2000, "hard": 1000},
            },
            "intervals",
            [],
        ),
        (
            {"sport_type": "TrailRun", "moving_time": 3600, "total_elevation_gain": 700},
            "aerobic",
            ["vert"],
        ),
        ({"sport_type": "WeightTraining", "moving_time": 2400}, "strength", []),
        ({"sport_type": "Ride", "moving_time": 3600, "intensity_hrr": 0.6}, "easy", ["cross"]),
    ],
)
def test_activity_labels(activity: dict[str, Any], label: str, tags: list[str]) -> None:
    from trailtraining.analysis.labels import label_activity

    out = label_activity(activity)
    assert out["session_label"] == label
    assert out["tags"] == tags


def test_subjective_strain_and_weight() -> None:
    from trailtraining.analysis.wellness import latest_weight_kg, subjective_strain

    assert subjective_strain({"sleep": {"fatigue": 1, "soreness": 1}}) == 0.0
    assert subjective_strain({"sleep": {"fatigue": 4, "mood": 4}}) == 1.0
    assert subjective_strain({"sleep": {"fatigue": -1}}) is None
    days = [{"sleep": {"weightKg": w}} for w in (70.0, 70.4, 90.0, 70.2)]
    assert latest_weight_kg(days) == pytest.approx(70.3)


def test_intervals_keeps_weight_and_subjective_fields() -> None:
    from trailtraining.pipelines.intervals import normalize_to_filtered_sleep

    out = normalize_to_filtered_sleep(
        {
            "id": "2026-12-01",
            "weight": 70.55,
            "sleepScore": 84,
            "fatigue": 3,
            "mood": 9,
            "steps": 9000,
        }
    )
    assert out["weightKg"] == 70.55
    assert out["sleepScore"] == 84
    assert out["fatigue"] == 3
    assert "mood" not in out  # outside the 1-4 scale
    assert out["steps"] == 9000


def test_subjective_ratings_move_readiness() -> None:
    from trailtraining.forecast.forecast import compute_readiness_and_risk

    base = _combined(40)
    poor = json.loads(json.dumps(base))
    for day in poor[-3:]:
        day["sleep"].update({"fatigue": 4, "soreness": 4, "stress": 3})
    neutral = compute_readiness_and_risk(base)
    tired = compute_readiness_and_risk(poor)
    assert tired.readiness_score < neutral.readiness_score
    assert tired.overreach_risk_score > neutral.overreach_risk_score
    assert tired.inputs["subjective_days_3d"] == 3


# --- status, adherence, race ---------------------------------------------------


def test_status_report_basics() -> None:
    from trailtraining.analysis.render import render_status_text
    from trailtraining.analysis.status import build_status_report

    report = build_status_report(_annotated(_combined()), today=TODAY, weeks=12)
    assert len(report["weeks"]) == 12
    cur = report["current"]
    assert cur["form"] in {"fresh", "neutral", "productive fatigue", "very tired"}
    assert cur["consistency"]["weeks_with_3plus_sessions_of_last_8"] >= 7
    assert cur["intensity_28d"]["share_of_known"]["easy"] > 0.5
    assert report["flags"] == []
    text = render_status_text(report)
    assert "Training status" in text and "Last 8 weeks" in text


def test_status_flags_load_spike_injury_and_under_fueling() -> None:
    from trailtraining.analysis.status import build_status_report

    combined = _combined()
    for day in combined[-7:]:
        day["activities"].append(_run_act(date.fromisoformat(day["date"]), minutes=90, hr=165))
        day["sleep"]["restingHeartRate"] = 54
        day["sleep"]["weightKg"] = 67.5
    combined[-1]["sleep"]["injury"] = 3
    report = build_status_report(_annotated(combined), today=TODAY)
    codes = {f["code"] for f in report["flags"]}
    assert {"load_spike", "injury", "under_fueling"} <= codes


def test_stale_data_is_flagged() -> None:
    from trailtraining.analysis.status import build_status_report

    combined = _combined(end=TODAY - timedelta(days=6))
    report = build_status_report(_annotated(combined), today=TODAY)
    assert "stale_data" in {f["code"] for f in report["flags"]}


def test_adherence_statuses() -> None:
    from trailtraining.analysis.adherence import build_adherence

    start = TODAY - timedelta(days=5)
    plan = _plan(start, days=7)
    days = plan["plan"]["days"]
    days[0].update(is_rest_day=False, duration_minutes=60, is_hard_day=True, session_type="tempo")
    days[1].update(is_rest_day=False, duration_minutes=60, is_hard_day=False)
    days[2].update(is_rest_day=False, duration_minutes=60, is_hard_day=False)
    days[3].update(is_rest_day=True, duration_minutes=0, is_hard_day=False)
    days[4].update(is_rest_day=True, duration_minutes=0, is_hard_day=False)
    combined: list[dict[str, Any]] = [
        {
            "date": (start + timedelta(days=0)).isoformat(),
            "activities": [_run_act(start, 62, hr=170)],
        },
        {"date": (start + timedelta(days=1)).isoformat(), "activities": [_run_act(start, 30)]},
        {"date": (start + timedelta(days=2)).isoformat(), "activities": []},
        {
            "date": (start + timedelta(days=3)).isoformat(),
            "activities": [_run_act(start, 20, hr=120)],
        },
        {"date": (start + timedelta(days=4)).isoformat(), "activities": [_run_act(start, 90)]},
    ]
    _annotated(combined)
    adh = build_adherence(plan, combined)
    assert adh is not None
    statuses = [d["status"] for d in adh["days"]]
    assert statuses == ["done", "partial", "missed", "rest", "extra"]
    s = adh["summary"]
    assert s["key_sessions_done"] == 1 and s["key_sessions_planned"] == 1
    assert s["rest_days_trained"] == 1
    assert len(adh["upcoming"]) == 2


def test_race_goal_parsing_and_checks() -> None:
    from trailtraining.analysis.race import build_race_readiness, parse_race_goal

    goal = "50k trail race, 2,500 m climbing on 2027-02-14"
    parsed = parse_race_goal(goal, today=TODAY)
    assert parsed["distance_km"] == 50
    assert parsed["elevation_m"] == 2500
    assert parsed["race_date"] == "2027-02-14"
    assert parse_race_goal("Marathon in April", today=TODAY)["distance_km"] == 42.2

    readiness = build_race_readiness(goal, _annotated(_combined()), today=TODAY)
    assert readiness is not None and readiness["phase"] == "build"
    codes = {c["code"]: c["status"] for c in readiness["checks"]}
    assert codes["long_run"] == "behind"  # longest 18 km vs ~30 km target
    assert codes["weekly_vert"] == "behind"


# --- nutrition ----------------------------------------------------------------


def test_fueling_bands_and_grams() -> None:
    from trailtraining.nutrition.targets import targets_for_day

    rest = targets_for_day({"date": "2027-01-01", "is_rest_day": True}, weight=70)
    easy = targets_for_day({"date": "2027-01-01", "duration_minutes": 45}, weight=70)
    long = targets_for_day(
        {"date": "2027-01-01", "duration_minutes": 180, "session_type": "long"}, weight=70
    )
    assert rest.band == "rest" and rest.session.during_carbs_g_per_h is None
    assert easy.band == "light" and easy.carbs_g == (210, 350)
    assert long.band == "high"
    assert long.session.during_carbs_g_per_h == (60, 90)
    assert long.session.during_sodium_mg_per_h == (300, 600)
    bumped = targets_for_day(
        {"date": "2027-01-01", "is_rest_day": True},
        weight=None,
        next_day={"duration_minutes": 200},
    )
    assert bumped.band == "high" and bumped.carbs_g is None
    assert "Tomorrow" in bumped.notes[0]


def test_nutrition_targets_from_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining.nutrition.targets import build_nutrition_targets, fueling_details

    combined = _annotated(_combined())
    targets = build_nutrition_targets(
        _plan(TODAY, 7),
        combined,
        goal="50k trail, 2500m, 2027-02-14",
        today=TODAY,
        env={"TRAILTRAINING_DIET_NOTES": "vegetarian"},
    )
    assert targets["weight_kg"] == 70.0 and targets["weight_source"] == "wellness data"
    assert len(targets["days"]) == 7
    assert targets["diet_notes"] == "vegetarian"
    race = targets["race_fueling"]
    assert race["expected_hours"] and race["expected_hours"] > 3
    assert race["during_carbs_g_per_h"] == (60, 90)
    assert race["carb_loading_g_per_day"] == (700, 840)
    blob = json.dumps({"days": targets["days"], "race": targets["race_fueling"]}).lower()
    assert "kcal" not in blob and "calorie" not in blob
    assert any("not medical advice" in s for s in targets["safety"])
    assert fueling_details(targets["days"][0])[0]


def test_prompt_extras(tmp_path: Path) -> None:
    from trailtraining.llm.prompt_extras import build_prompt_extras
    from trailtraining.util.state import save_json

    save_json(tmp_path / "coach_brief_training-plan.json", _plan(TODAY, 7), compact=False)
    combined = _annotated(_combined())
    meal = "\n".join(build_prompt_extras("meal-plan", combined, tmp_path, goal="", today=TODAY))
    assert "## Training status" in meal and "## Fueling targets" in meal
    assert "Never set calorie targets" in meal
    status = "\n".join(
        build_prompt_extras("recovery-status", combined, tmp_path, goal="", today=TODAY)
    )
    assert "## Training status" in status and "Fueling targets" not in status
    assert build_prompt_extras("unknown", combined, tmp_path, goal="", today=TODAY) == []


# --- today / report -----------------------------------------------------------


def test_today_advice() -> None:
    from trailtraining.commands.insight_commands import _advice

    hard = {"is_hard_day": True, "is_rest_day": False}
    assert "swapping" in _advice("fatigued", "low", hard, [])
    assert _advice("steady", "low", hard, []) == "Go as planned."
    assert "injury" in _advice("primed", "low", hard, [{"code": "injury"}])
    assert "Rest day" in _advice("steady", "low", {"is_rest_day": True}, [])
    assert "fresh" in _advice("primed", "low", None, [])


def test_today_brief_and_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining.commands.insight_commands import build_today_brief
    from trailtraining.report.html import build_report_html
    from trailtraining.util.state import save_json

    combined = _annotated(_combined())
    save_json(tmp_path / "combined_summary.json", combined, compact=True)
    plan = _plan(TODAY - timedelta(days=1), 7)
    save_json(tmp_path / "coach_brief_training-plan.json", plan, compact=False)
    monkeypatch.delenv("TRAILTRAINING_PRIMARY_GOAL", raising=False)

    text, summary = build_today_brief(tmp_path, today=TODAY)
    assert "Readiness" in text and "Today:" in text and "->" in text
    assert summary["today"]["date"] == TODAY.isoformat()

    from trailtraining.analysis.status import build_status_report

    page = build_report_html(
        build_status_report(combined, today=TODAY, plan=plan), combined, plan=plan
    )
    assert page.startswith("<!DOCTYPE html>") and "<svg" in page
    assert "Fitness, fatigue and form" in page and "Weekly training load" in page
    assert 'src="http' not in page and "<script" not in page  # self-contained


# --- usage ----------------------------------------------------------------------


class _Usage:
    def __init__(self, i: int, o: int, cost: float | None = None) -> None:
        self.input_tokens, self.output_tokens = i, o
        self.model_extra = {"cost": cost} if cost is not None else {}


class _Resp:
    def __init__(self, usage: Any) -> None:
        self.usage = usage


def test_usage_tracking(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from trailtraining.llm import usage

    monkeypatch.setattr(usage, "log_path", lambda: tmp_path / "llm_usage.jsonl")
    usage.reset_session()
    usage.set_context(command="coach")
    usage.record(_Resp(_Usage(1000, 200, 0.01)), model="m1")
    usage.record(_Resp(_Usage(500, 100)), model="m2")
    line = usage.session_summary_line()
    assert line == "AI usage: 2 call(s) · 1,500 tokens in / 300 out · $0.010+"
    report = usage.usage_report(30)
    assert report["total"]["calls"] == 2
    assert set(report["by_model"]) == {"m1", "m2"}
    usage.reset_session()
    assert usage.session_summary_line() is None


# --- settings / completion / schedule --------------------------------------------


def test_config_set_unset_preserves_comments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from trailtraining import settings
    from trailtraining.util.errors import ConfigError

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    path = settings.profile_path("me")
    path.parent.mkdir(parents=True)
    path.write_text("# my profile\nTRAILTRAINING_MAX_HR=180\nexport TRAILTRAINING_MAX_HR=181\n")

    settings.set_value("me", "trailtraining_max_hr", "188")
    settings.set_value("me", "TRAILTRAINING_DIET_NOTES", 'vegetarian, "no nuts"')
    text = path.read_text()
    assert text.startswith("# my profile\n")
    assert text.count("TRAILTRAINING_MAX_HR") == 1 and 'TRAILTRAINING_MAX_HR="188"' in text
    assert settings.read_profile_values(path)["TRAILTRAINING_DIET_NOTES"] == 'vegetarian, "no nuts"'
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert settings.unset_value("me", "TRAILTRAINING_MAX_HR") is True
    assert "TRAILTRAINING_MAX_HR" not in path.read_text()
    with pytest.raises(ConfigError, match="Unknown setting"):
        settings.set_value("me", "NOPE", "1")


def test_config_show_masks_secrets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from trailtraining import settings

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    settings.set_value("me", "OPENROUTER_API_KEY", "sk-or-v1-abcdef123456")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-abcdef123456")
    monkeypatch.setenv("TRAILTRAINING_MAX_HR", "190")
    rows = {r["key"]: r for r in settings.describe_settings("me")}
    assert rows["OPENROUTER_API_KEY"]["value"] == "sk-o…56"
    assert rows["OPENROUTER_API_KEY"]["source"] == "profile"
    assert rows["TRAILTRAINING_MAX_HR"]["source"] == "environment"
    assert rows["TRAILTRAINING_PLAN_DAYS"]["source"] in {"default", "environment"}


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_completion_scripts(shell: str) -> None:
    from trailtraining.commands.parser import build_parser
    from trailtraining.shell_tools import completion_script

    script = completion_script(shell, build_parser())
    for word in ("today", "status", "plan-to-ics"):
        assert word in script
    assert ("-l profile" if shell == "fish" else "--profile") in script
    if shell == "zsh":
        assert "bashcompinit" in script


def test_schedule_crontab(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from trailtraining import shell_tools
    from trailtraining.util.errors import ConfigError

    with pytest.raises(ConfigError):
        shell_tools._parse_time("25:00")

    monkeypatch.delenv("TRAILTRAINING_HOME", raising=False)
    crontab = {"text": "0 1 * * * other-job\n"}

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        class R:
            returncode = 0
            stdout = crontab["text"]
            stderr = ""

        if cmd[:2] == ["crontab", "-"]:
            crontab["text"] = kw["input"]
        return R()

    monkeypatch.setattr(shell_tools.sys, "platform", "linux")
    monkeypatch.setattr(shell_tools.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(shell_tools.subprocess, "run", fake_run)

    msg = shell_tools.install_schedule("me", "06:30", log_dir=tmp_path)
    assert "06:30" in msg
    assert (
        "30 6 * * * /usr/bin/trailtraining --profile me today --quiet --notify" in crontab["text"]
    )
    assert "other-job" in crontab["text"]
    assert shell_tools.schedule_status("me") == "Daily at 06:30 (crontab)"
    assert shell_tools.remove_schedule("me") == "Daily sync removed."
    assert "trailtraining" not in crontab["text"] and "other-job" in crontab["text"]


def test_schedule_launchd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import plistlib

    from trailtraining import shell_tools

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        calls.append(cmd)

        class R:
            returncode = 0
            stderr = ""

        return R()

    monkeypatch.setattr(shell_tools.sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(shell_tools.shutil, "which", lambda name: "/opt/bin/trailtraining")
    monkeypatch.setattr(shell_tools.subprocess, "run", fake_run)
    if not hasattr(os, "getuid"):
        monkeypatch.setattr(os, "getuid", lambda: 501, raising=False)

    shell_tools.install_schedule("me", "07:05", log_dir=tmp_path / "logs")
    plist_path = shell_tools.launchd_plist_path("me")
    data = plistlib.loads(plist_path.read_bytes())
    assert data["ProgramArguments"][-3:] == ["today", "--quiet", "--notify"]
    assert data["StartCalendarInterval"] == {"Hour": 7, "Minute": 5}
    assert any(c[:2] == ["launchctl", "bootstrap"] for c in calls)
    assert (shell_tools.schedule_status("me") or "").startswith("Daily at 07:05")
    assert shell_tools.remove_schedule("me") == "Daily sync removed."
    assert not plist_path.exists()


# --- heart-rate streams ----------------------------------------------------------


def test_histogram_ignores_gaps_and_bad_values() -> None:
    from trailtraining.pipelines.strava_streams import histogram_from_streams

    hist = histogram_from_streams([0, 1, 2, 3, 100, 101], [120, 121, 123, 300, 150, 152])
    assert hist == {"120": 2, "150": 1}


class _FakeSession(requests.Session):
    def __init__(self, statuses: list[int]) -> None:
        super().__init__()
        self.statuses = statuses
        self.calls = 0

    def get(self, url: Any, **kwargs: Any) -> requests.Response:
        self.calls += 1
        resp = requests.Response()
        resp.status_code = self.statuses.pop(0) if self.statuses else 200
        resp._content = json.dumps(
            {"time": {"data": list(range(0, 600))}, "heartrate": {"data": [150] * 600}}
        ).encode()
        return resp


def test_fill_histograms_respects_limit_and_rate_limit() -> None:
    from trailtraining.pipelines.strava_streams import (
        carry_over_histograms,
        fetch_hr_histogram,
        fill_histograms,
    )

    acts = [
        {"id": i, "start_date": f"2026-12-{i + 1:02d}", "average_heartrate": 140} for i in range(5)
    ]
    acts.append({"id": 99, "start_date": "2026-12-20"})  # no HR: skipped
    session = _FakeSession([200, 429])
    counts = fill_histograms(lambda i: fetch_hr_histogram(session, "tok", i), acts, limit=4)
    assert counts == {"fetched": 1, "remaining": 4}
    assert "hr_histogram" in acts[4]  # newest first
    assert session.calls == 2

    merged = [{"id": 4, "average_heartrate": 140}]
    carry_over_histograms(acts, merged)
    assert merged[0]["hr_histogram"] == acts[4]["hr_histogram"]


def test_stream_histogram_scores_intervals_higher_than_average_hr() -> None:
    from trailtraining.analysis.labels import label_activity
    from trailtraining.metrics.effort import HeartRateProfile, score_activity

    profile = HeartRateProfile(max_hr=190, resting_hr=50)
    # 6 x 4 min hard (175 bpm) with 4 min easy recoveries (130 bpm): average ~152.
    intervals = {
        "sport_type": "Run",
        "moving_time": 2880,
        "average_heartrate": 152,
        "hr_histogram": {"175": 1440, "130": 1440},
    }
    from_stream = score_activity(intervals, profile)
    from_avg = score_activity({k: v for k, v in intervals.items() if k != "hr_histogram"}, profile)
    assert from_stream["load_basis"] == "heart_rate_stream"
    assert from_stream["load_factor"] > from_avg["load_factor"]
    assert from_stream["hr_zone_seconds"]["hard"] == 1440
    assert label_activity({**intervals, **from_stream})["session_label"] == "intervals"


# --- calendar fueling & cycle provider ------------------------------------------


def test_calendar_events_include_fueling(tmp_path: Path) -> None:
    from trailtraining.ics_export import export_plan_to_ics
    from trailtraining.util.state import save_json

    plan = _plan(TODAY, 7)
    plan["plan"]["days"][0].update(is_rest_day=False, duration_minutes=150, session_type="long")
    save_json(tmp_path / "coach_brief_training-plan.json", plan, compact=False)
    save_json(tmp_path / "combined_summary.json", _annotated(_combined()), compact=True)

    _, ics_path = export_plan_to_ics(str(tmp_path))
    text = ics_path.read_text().replace("\r\n ", "")
    assert "Fuel:" in text and "g carbs/h" in text
    _, ics_path = export_plan_to_ics(str(tmp_path), include_fueling=False)
    assert "Fuel:" not in ics_path.read_text()


def test_cycle_uses_garmin_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    import trailtraining.pipelines.run_all as run_all
    from trailtraining.commands import llm_commands as lc
    from trailtraining.commands.parser import build_parser

    called: dict[str, Any] = {}

    def stop_after_fetch(**kw: Any) -> None:
        called.update(kw)
        raise SystemExit(5)

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(run_all, "main", stop_after_fetch)
    args = build_parser().parse_args(["run-training-cycle", "--wellness-provider", "garmin"])
    assert args.soft_eval_runs == 1
    with pytest.raises(SystemExit) as exc:
        lc.cmd_run_training_cycle(args)
    assert exc.value.code == 5
    assert called["wellness_provider"] == "garmin"


def test_new_commands_parse() -> None:
    from trailtraining.commands.parser import build_parser

    p = build_parser()
    assert p.parse_args(["today", "--no-fetch"]).no_fetch
    assert p.parse_args(["status", "--weeks", "4"]).weeks == 4
    assert p.parse_args(["config", "set", "A", "b"]).config_action == "set"
    assert p.parse_args(["schedule", "install", "--time", "05:45"]).time == "05:45"
    assert p.parse_args(["coach", "--prompt", "race-fueling"]).prompt == "race-fueling"
    assert sys.version_info >= (3, 10)


def test_fueling_details_formatting() -> None:
    from dataclasses import asdict

    from trailtraining.nutrition.targets import fueling_details, targets_for_day

    short = asdict(targets_for_day({"date": "2027-01-01", "duration_minutes": 40}, weight=70))
    long = asdict(targets_for_day({"date": "2027-01-01", "duration_minutes": 100}, weight=70))
    assert "During: Water as needed; no fuel required." in fueling_details(short)
    assert any(
        line.startswith("During: 30-60 g carbs/h, 400-800 ml fluid/h. Start fueling")
        for line in fueling_details(long)
    )


def test_status_and_fuel_publish_to_reports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    import argparse

    from trailtraining import home
    from trailtraining.commands import insight_commands
    from trailtraining.util.state import save_json

    base = tmp_path / "data"
    (base / "prompting").mkdir(parents=True)
    save_json(base / "prompting" / "combined_summary.json", _combined(), compact=False)
    save_json(
        base / "prompting" / "coach_brief_training-plan.json", _plan(date.today(), 7), compact=False
    )
    monkeypatch.setenv("TRAILTRAINING_BASE_DIR", str(base))
    monkeypatch.setenv("TRAILTRAINING_PROFILE", "me")

    insight_commands.cmd_status(argparse.Namespace(weeks=4, explain=False, model=None, json=False))
    insight_commands.cmd_fuel(argparse.Namespace(json=False, days=3))
    out = capsys.readouterr().out

    reports = home.reports_dir("me")
    assert (reports / "status.txt").read_text().strip()
    fueling = (reports / "fueling.txt").read_text()
    assert fueling.startswith("Fueling targets") and "not medical advice" in fueling.lower()
    assert "[Report]" in out and (base / "prompting" / "nutrition_targets.json").exists()
