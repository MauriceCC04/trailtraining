"""Bugs found in the full audit: mixed profiles, sign-in prompts, stale data, privacy."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from trailtraining.commands import common


def _history(hours: float) -> list[dict[str, Any]]:
    today = date.today()
    return [
        {
            "date": (today - timedelta(days=i)).isoformat(),
            "sleep": None,
            "activities": [
                {"id": i, "sport_type": "Run", "moving_time": hours * 3600, "distance": 9000}
            ],
        }
        for i in range(70, 0, -2)
    ]


@pytest.fixture
def two_people(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name, hours in (("me", 2.0), ("mom", 0.5)):
        data = tmp_path / name / ".data" / "prompting"
        data.mkdir(parents=True)
        (tmp_path / name / "settings.env").write_text(f"STRAVA_CLIENT_ID={name}-app\n")
        (data / "combined_summary.json").write_text(json.dumps(_history(hours)))
    (tmp_path / ".active-profile").write_text("me")
    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path))
    for key in ("TRAILTRAINING_PROFILE", "TRAILTRAINING_BASE_DIR", "STRAVA_CLIENT_ID"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


def test_all_keeps_each_persons_data_separate(two_people: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "trailtraining.cli", "status", "--all"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    mine = (two_people / "me" / "Reports" / "status.txt").read_text(encoding="utf-8")
    hers = (two_people / "mom" / "Reports" / "status.txt").read_text(encoding="utf-8")

    def hard_week(text: str) -> float:
        line = next(x for x in text.splitlines() if x.startswith("Typical hard week"))
        return float(line.split(":")[1].split(" h")[0])

    assert hard_week(mine) > 3 * hard_week(hers)


def test_switching_profiles_forgets_the_first_ones_settings(two_people: Path) -> None:
    common.apply_profile("me")
    assert os.environ["STRAVA_CLIENT_ID"] == "me-app"
    child = common.environment_for_other_profile()
    assert "STRAVA_CLIENT_ID" not in child and "TRAILTRAINING_BASE_DIR" not in child
    common.apply_profile("mom")
    assert os.environ["STRAVA_CLIENT_ID"] == "mom-app"
    assert os.environ["TRAILTRAINING_BASE_DIR"] == str(two_people / "mom" / ".data")


def test_shell_settings_still_win(two_people: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRAVA_CLIENT_ID", "from-shell")
    common.apply_profile("me")
    common.apply_profile("mom")
    assert os.environ["STRAVA_CLIENT_ID"] == "from-shell"
    assert common.environment_for_other_profile()["STRAVA_CLIENT_ID"] == "from-shell"


def test_today_never_starts_a_browser_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining.data.strava import StravaOAuthConfig
    from trailtraining.pipelines import strava
    from trailtraining.util.errors import ConfigError

    cfg = StravaOAuthConfig("1", "s", "http://127.0.0.1:5000/authorization")
    monkeypatch.setattr(strava, "get_valid_token", lambda _cfg: None)
    monkeypatch.setattr(strava, "_interactive_authorize", lambda _cfg: {"access_token": "x"})
    assert strava._get_or_auth_token(cfg) == {"access_token": "x"}
    monkeypatch.setenv(strava.NO_SIGN_IN_ENV, "1")
    with pytest.raises(ConfigError, match="auth-strava"):
        strava._get_or_auth_token(cfg)


def test_activities_deleted_on_strava_are_dropped() -> None:
    from trailtraining.pipelines.strava import _drop_deleted

    after = int(datetime(2026, 12, 10, tzinfo=timezone.utc).timestamp())
    old = {"id": 1, "start_date": "2026-12-01T08:00:00Z"}
    kept = {"id": 2, "start_date": "2026-12-12T08:00:00Z"}
    deleted = {"id": 3, "start_date": "2026-12-13T08:00:00Z"}
    saved = [old, kept, deleted]
    assert _drop_deleted(saved, [kept], after_unix=after) == [old, kept]
    assert _drop_deleted(saved, [], after_unix=after) == saved  # an empty reply proves nothing


def test_todays_session_is_not_missed_in_the_morning() -> None:
    from trailtraining.analysis.status import build_status_report

    today = date(2026, 12, 23)
    history: list[dict[str, Any]] = [
        {"date": "2026-12-21", "activities": []},
        {
            "date": "2026-12-22",
            "activities": [{"sport_type": "Run", "moving_time": 3600, "distance": 10000}],
        },
        {"date": "2026-12-23", "sleep": {"sleepTimeSeconds": 28000}, "activities": []},
    ]
    plan = {
        "plan": {
            "days": [
                {"date": d, "session_type": "easy", "duration_minutes": 60}
                for d in ("2026-12-21", "2026-12-22", "2026-12-23")
            ]
        }
    }
    adherence = build_status_report(history, today=today, plan=plan)["adherence"]
    assert adherence["summary"]["sessions_missed"] == 1  # the 21st, not today
    assert adherence["upcoming"][0]["date"] == "2026-12-23"
    later = build_status_report(history, today=date(2026, 12, 24), plan=plan)["adherence"]
    assert later["summary"]["sessions_missed"] == 2


def test_mac_notifications_keep_special_characters(monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining.commands import insight_commands

    calls: list[list[str]] = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/osascript")
    monkeypatch.setattr("subprocess.run", lambda cmd, **_kw: calls.append(cmd))
    insight_commands._notify("TrailTraining", 'Readiness 85/100 · "easy"')
    assert "·" in calls[0][2] and "\\u" not in calls[0][2] and '\\"easy\\"' in calls[0][2]


def test_schedules_pass_on_a_custom_folder_and_match_exact_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from trailtraining import shell_tools

    crontab = {"text": "0 5 * * * x # trailtraining:mem\n"}

    def fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd == ["crontab", "-"]:
            crontab["text"] = kw["input"]
        return subprocess.CompletedProcess(cmd, 0, stdout=crontab["text"], stderr="")

    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path / "My TT"))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("subprocess.run", fake_run)
    assert shell_tools.schedule_status("me") is None
    shell_tools.install_schedule("me", "06:30", log_dir=tmp_path)
    assert "TRAILTRAINING_HOME=" in crontab["text"] and "trailtraining:mem" in crontab["text"]
    shell_tools.remove_schedule("me")
    assert crontab["text"].strip() == "0 5 * * * x # trailtraining:mem"


def test_schedule_remove_all(monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining import shell_tools
    from trailtraining.commands.parser import build_parser
    from trailtraining.commands.tools_commands import cmd_schedule

    removed: list[str] = []

    def fake_remove(profile: str) -> str:
        removed.append(profile)
        return "ok"

    monkeypatch.setattr(shell_tools, "remove_schedule", fake_remove)
    args = build_parser().parse_args(["schedule", "remove", "--all"])
    cmd_schedule(args)
    cmd_schedule(argparse.Namespace(schedule_action="remove", all=False))
    assert removed[0] == "all" and removed[1] != "all"


def test_clean_keeps_a_backup(tmp_path: Path) -> None:
    from trailtraining.pipelines.run_all import _backup_and_clean

    folder = tmp_path / "prompting"
    folder.mkdir()
    for text in ("first", "second"):
        (folder / "plan.json").write_text(text)
        _backup_and_clean(folder, tmp_path / "backup")
        assert not any(folder.iterdir())
        assert (tmp_path / "backup" / "prompting" / "plan.json").read_text() == text
    _backup_and_clean(folder, tmp_path / "backup")  # already empty: keep the backup
    assert (tmp_path / "backup" / "prompting" / "plan.json").exists()


def test_identity_details_are_not_kept_for_the_ai(tmp_path: Path) -> None:
    from trailtraining.data.garmin import format_personal_data, shorten_rhr

    source, out = tmp_path / "in.json", tmp_path / "out.json"
    source.write_text(
        json.dumps(
            {
                "userInfo": {"birthDate": "1970-01-01", "fullName": "A B", "age": 56},
                "biometricProfile": None,
            }
        )
    )
    format_personal_data(str(source), str(out))
    assert json.loads(out.read_text())["userInfo"] == {"age": 56}
    source.write_text(json.dumps([None, {"allMetrics": None}]))
    shorten_rhr(str(source), str(out))
    assert json.loads(out.read_text()) == []


def test_revision_keeps_dates_and_rejects_missing_days() -> None:
    from trailtraining.llm.revise import _keep_plan_identity
    from trailtraining.util.errors import ArtifactError

    original = {
        "meta": {"plan_start": date(2026, 12, 22), "plan_days": 2, "style": "trail"},
        "plan": {"days": [{"date": date(2026, 12, 22)}, {"date": date(2026, 12, 23)}]},
    }
    revised: dict[str, Any] = {
        "meta": {"plan_start": "2025-01-01", "plan_days": 7, "style": "run"},
        "plan": {"days": [{"date": "2025-01-01"}, {"date": "2025-01-02"}]},
    }
    _keep_plan_identity(original, revised)
    assert [d["date"] for d in revised["plan"]["days"]] == ["2026-12-22", "2026-12-23"]
    assert revised["meta"] == {"plan_start": "2026-12-22", "plan_days": 2, "style": "trail"}
    revised["plan"]["days"].pop()
    with pytest.raises(ArtifactError, match="1 days instead of 2"):
        _keep_plan_identity(original, revised)


def test_days_with_empty_sleep_rows_are_not_counted() -> None:
    from trailtraining.data.combine import _compute_rollup

    end = date(2026, 12, 21)
    rows = [
        {"date": "2026-12-20", "sleep": {"sleepTimeSeconds": -1, "restingHeartRate": -1}},
        {"date": "2026-12-21", "sleep": {"sleepTimeSeconds": 28000}},
    ]
    assert _compute_rollup(rows, end_date=end, window_days=7)["sleep_days_with_data"] == 1


def test_garmin_failure_is_a_clear_message(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from trailtraining.pipelines import garmin
    from trailtraining.util.errors import ConfigError, ExternalServiceError

    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path))
    monkeypatch.setenv("TRAILTRAINING_BASE_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(garmin.download_garmin_data, "write_config", lambda **_kw: None)
    monkeypatch.delenv("GARMINGDB_CLI", raising=False)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    with pytest.raises(ConfigError, match="GarminDb"):
        garmin.main()
    monkeypatch.setenv("GARMINGDB_CLI", "/x/garmindb_cli")
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bad login"),
    )
    with pytest.raises(ExternalServiceError) as err:
        garmin.main()
    assert "bad login" in (err.value.hint or "")


def test_evaluator_sees_every_day_of_a_long_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining.llm import soft_eval

    plan = {
        "meta": {"style": "trailrunning"},
        "plan": {"days": [{"date": f"day-{i}", "purpose": "x" * 1500} for i in range(1, 29)]},
    }
    prompts: list[str] = []

    class Response:
        output_text = '{"preferred": "tie"}'

    def fake_call(_client: Any, kwargs: dict[str, Any], _schema: Any) -> Response:
        prompts.append(kwargs["input"])
        return Response()

    monkeypatch.setattr(soft_eval, "make_openrouter_client", lambda: None)
    monkeypatch.setattr(soft_eval, "call_with_schema", fake_call)
    soft_eval.compare_plans(plan, plan, None, soft_eval.SoftEvalConfig(enabled=True))
    assert prompts[0].count('"day-28"') == 2


def test_init_force_keeps_the_old_settings(tmp_path: Path) -> None:
    from trailtraining.init_profile import _write_private

    path = tmp_path / "settings.env"
    _write_private(path, "OLD=1")
    _write_private(path, "NEW=1")
    backup = tmp_path / "settings.env.bak"
    assert path.read_text() == "NEW=1" and backup.read_text() == "OLD=1"
    assert os.name == "nt" or backup.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    ("text", "expected", "approximate"),
    [
        ("Marathon 15 July 2027", "2027-07-15", False),
        ("Marathon on 15th of July", "2027-07-15", False),
        ("Marathon July 15", "2027-07-15", False),
        ("Marathon July 15th, 2027, 8 h/week", "2027-07-15", False),
        ("10k on Dec 5", "2027-12-05", False),
        ("Marathon in June 8 h/week", "2027-06-30", True),
        ("Marathon in July 2027", "2027-07-31", True),
        ("I may run a half marathon in October", "2027-10-31", True),
        ("Trail race in May", "2027-05-31", True),
        ("Marathon Feb 30 2027", "2027-02-28", True),
    ],
)
def test_goal_dates_keep_the_named_day(text: str, expected: str, approximate: bool) -> None:
    from trailtraining.goal import parse_goal_text

    event = parse_goal_text(text, today=date(2026, 12, 21)).event
    assert (event.date, event.approximate_date) == (expected, approximate)


def _strava_reply(status: int, body: str) -> Any:
    import requests

    resp = requests.Response()
    resp.status_code, resp._content = status, body.encode()

    class Session:
        def request(self, *_a: Any, **_kw: Any) -> requests.Response:
            return resp

    return Session()


def test_strava_403_says_when_the_app_is_switched_off() -> None:
    from trailtraining.pipelines import strava
    from trailtraining.util.errors import ExternalServiceError

    inactive = (
        '{"message":"Forbidden","errors":[{"resource":"Application",'
        '"field":"Status","code":"Inactive"}]}'
    )
    with pytest.raises(ExternalServiceError, match="switched off") as err:
        strava._api_get(_strava_reply(403, inactive), "/athlete/activities", "token")
    assert "subscription" in (err.value.hint or "")
    with pytest.raises(ExternalServiceError, match="HTTP 403") as other:
        strava._api_get(_strava_reply(403, "something else"), "/athlete/activities", "token")
    assert "something else" in (other.value.hint or "")


def test_today_shows_how_to_fix_a_failed_update(
    two_people: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trailtraining.commands import insight_commands
    from trailtraining.pipelines import run_all_intervals
    from trailtraining.util.errors import ExternalServiceError

    common.apply_profile("mom")
    tokens = two_people / "mom" / ".data" / "tokens"
    tokens.mkdir()
    (tokens / "strava_token.json").write_text("{}")
    monkeypatch.setenv("TRAILTRAINING_WELLNESS_PROVIDER", "intervals")
    monkeypatch.setenv("INTERVALS_API_KEY", "x")

    def refuse() -> None:
        raise ExternalServiceError(message="Strava said no", hint="Do this instead.")

    monkeypatch.setattr(run_all_intervals, "main", refuse)
    warning = insight_commands._fetch_latest(False) or ""
    assert "Strava said no" in warning and "Do this instead." in warning


def test_sign_in_names_the_connected_account(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trailtraining.data.strava import StravaOAuthConfig
    from trailtraining.pipelines import strava

    class Server:
        def __init__(self, *_a: Any, **_kw: Any) -> None: ...
        def start(self) -> None: ...
        def close(self) -> None: ...
        def wait_for_code(self, timeout: float) -> str:
            return "code"

    token = {"access_token": "x", "athlete": {"firstname": "Ann", "lastname": "Example"}}
    monkeypatch.setattr(strava, "AuthCallbackServer", Server)
    monkeypatch.setattr(strava, "exchange_code_for_token", lambda *_a: token)
    cfg = StravaOAuthConfig("1", "s", "http://127.0.0.1:5000/authorization")
    strava._interactive_authorize(cfg, tmp_path / "t.json", open_browser=False)
    out = capsys.readouterr().out
    assert "Ann Example's Strava account" in out and "approval_prompt=force" in out
