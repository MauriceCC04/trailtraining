"""The ~/TrailTraining folder layout, migration from the old layout, profiles and --all."""

from __future__ import annotations

import argparse
import os
import stat
from pathlib import Path

import pytest
from trailtraining import home, migrate


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("TRAILTRAINING_HOME", raising=False)
    monkeypatch.delenv("TRAILTRAINING_PROFILE", raising=False)
    monkeypatch.delenv("TRAILTRAINING_BASE_DIR", raising=False)
    return tmp_path


def _legacy_profile(root: Path, name: str, body: str = "") -> Path:
    path = root / ".trailtraining" / "profiles" / f"{name}.env"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def _new_profile(root: Path, name: str, body: str = "") -> Path:
    path = root / "TrailTraining" / name / "settings.env"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


# --- layout ------------------------------------------------------------------------


def test_new_profiles_live_in_one_visible_folder(fake_home):
    assert home.home_root() == fake_home / "TrailTraining"
    assert home.settings_file("me") == fake_home / "TrailTraining" / "me" / "settings.env"
    assert home.default_data_dir("me") == fake_home / "TrailTraining" / "me" / ".data"
    assert home.reports_dir("me") == fake_home / "TrailTraining" / "me" / "Reports"
    assert home.shared_settings_file() == fake_home / "TrailTraining" / "settings.env"


def test_trailtraining_home_overrides_the_root(fake_home, monkeypatch):
    monkeypatch.setenv("TRAILTRAINING_HOME", str(fake_home / "Dropbox" / "TT"))
    assert home.profile_dir("mom") == fake_home / "Dropbox" / "TT" / "mom"


def test_old_profiles_keep_their_paths_until_migrated(fake_home, monkeypatch):
    _legacy_profile(fake_home, "me")
    assert not home.uses_new_layout("me")
    assert home.settings_file("me") == fake_home / ".trailtraining" / "profiles" / "me.env"
    assert home.default_data_dir("me") == fake_home / "trailtraining-data" / "me"
    monkeypatch.setenv("TRAILTRAINING_BASE_DIR", str(fake_home / "trailtraining-me"))
    assert home.reports_dir("me") == fake_home / "trailtraining-me" / "Reports"
    assert home.garmin_dir("me") == fake_home / ".trailtraining" / "garmin" / "me"


def test_new_settings_win_over_a_leftover_old_file(fake_home):
    _legacy_profile(fake_home, "me")
    _new_profile(fake_home, "me")
    assert home.uses_new_layout("me")


def test_list_profiles_and_default_profile(fake_home, monkeypatch):
    assert home.default_profile() == "default"
    _new_profile(fake_home, "me")
    assert home.default_profile() == "me"  # the only profile
    _legacy_profile(fake_home, "mom")
    (fake_home / "TrailTraining" / "Reports-not-a-profile").mkdir()
    assert [(p.name, p.layout) for p in home.list_profiles()] == [("me", "new"), ("mom", "old")]
    assert home.default_profile() == "default"  # two profiles, none chosen

    home.set_active_profile("mom")
    assert home.read_active_profile() == "mom"
    assert home.default_profile() == "mom"
    monkeypatch.setenv("TRAILTRAINING_PROFILE", "me")
    assert home.default_profile() == "me"  # environment wins


def test_set_active_profile_rejects_unknown_and_bad_names(fake_home):
    from trailtraining.util.errors import ConfigError

    with pytest.raises(ConfigError, match="nobody"):
        home.set_active_profile("nobody")
    with pytest.raises(ConfigError):
        home.validate_name("../etc")


def test_publish_report_writes_into_reports(fake_home, monkeypatch):
    monkeypatch.setenv("TRAILTRAINING_PROFILE", "me")
    out = home.publish_report("today.txt", text="hello\n")
    assert out == fake_home / "TrailTraining" / "me" / "Reports" / "today.txt"
    assert out.read_text() == "hello\n"


def test_publish_latest_plan_copies_the_readable_plan(fake_home, monkeypatch, tmp_path):
    monkeypatch.setenv("TRAILTRAINING_PROFILE", "me")
    prompting = tmp_path / "p"
    prompting.mkdir()
    assert home.publish_latest_plan(prompting) is None
    (prompting / "coach_brief_training-plan.json").write_text("{}")
    (prompting / "coach_brief_training-plan.txt").write_text("week 1\n")
    out = home.publish_latest_plan(prompting)
    assert out is not None and out.name == "training-plan.txt"
    assert out.read_text() == "week 1\n"


# --- migrate -----------------------------------------------------------------------


def _two_old_profiles(root: Path) -> None:
    shared = "OPENROUTER_API_KEY=sk-same\nSTRAVA_CLIENT_ID=123\n"
    _legacy_profile(
        root,
        "me",
        shared + f"TRAILTRAINING_BASE_DIR={root}/trailtraining-me\nSTRAVA_CLIENT_SECRET=a\n",
    )
    _legacy_profile(
        root,
        "mom",
        shared + f"TRAILTRAINING_BASE_DIR={root}/trailtraining-mom\nSTRAVA_CLIENT_SECRET=b\n",
    )
    for name in ("me", "mom"):
        prompting = root / f"trailtraining-{name}" / "prompting"
        prompting.mkdir(parents=True)
        (prompting / "combined_summary.json").write_text("[]")
        (prompting / "report.html").write_text("<html></html>")
        (prompting / "selected-plan.json").write_text("{}")
        (prompting / "selected-plan.txt").write_text(f"{name} plan")
    (root / ".trailtraining" / "garmin" / "me").mkdir(parents=True)
    (root / ".trailtraining" / "garmin" / "me" / "session.json").write_text("{}")
    data = root / "trailtraining-data"
    for leftover in ("processing", "YOUR_PROFILE", "me"):
        (data / leftover).mkdir(parents=True)
    (root / ".GarminDb").mkdir()


def test_migrate_plan_is_a_dry_run(fake_home):
    _two_old_profiles(fake_home)
    plan = migrate.build_plan()
    text = migrate.describe(plan)

    assert [p.name for p in plan.actionable] == ["me", "mom"]
    assert plan.shared == {"OPENROUTER_API_KEY": "sk-same", "STRAVA_CLIENT_ID": "123"}
    assert "trailtraining-me ->" in text and "garmin" in text
    leftovers = {p.name for p, _ in plan.leftovers}
    assert leftovers == {"processing", "YOUR_PROFILE", "me", ".GarminDb"}
    # Nothing moved.
    assert (fake_home / "trailtraining-me" / "prompting").exists()
    assert not (fake_home / "TrailTraining").exists()


def test_migrate_moves_everything_and_keeps_backups(fake_home):
    _two_old_profiles(fake_home)
    done = migrate.apply(migrate.build_plan())
    root = fake_home / "TrailTraining"

    assert any("moved data" in line for line in done)
    me = root / "me"
    assert (me / ".data" / "prompting" / "combined_summary.json").exists()
    assert (me / ".data" / "garmin" / "session.json").exists()
    assert not (fake_home / "trailtraining-me").exists()
    assert (me / "Reports" / "report.html").exists()
    assert (me / "Reports" / "training-plan.txt").read_text() == "me plan"

    settings = (me / "settings.env").read_text()
    assert "STRAVA_CLIENT_SECRET=a" in settings
    assert "# TRAILTRAINING_BASE_DIR" in settings
    assert "\nOPENROUTER_API_KEY" not in settings
    assert stat.S_IMODE(os.stat(me / "settings.env").st_mode) == 0o600

    from trailtraining.settings import read_profile_values

    shared = read_profile_values(root / "settings.env")
    assert shared == {"OPENROUTER_API_KEY": "sk-same", "STRAVA_CLIENT_ID": "123"}
    assert (fake_home / ".trailtraining" / "profiles" / "me.env.migrated").exists()
    assert not (fake_home / ".trailtraining" / "profiles" / "me.env").exists()
    # Leftovers are left alone.
    assert (fake_home / "trailtraining-data" / "processing").exists()

    # Afterwards the profiles resolve to the new layout and nothing is left to do.
    assert home.uses_new_layout("me")
    assert home.default_data_dir("mom") == root / "mom" / ".data"
    assert migrate.build_plan().profiles == []


def test_migrate_refuses_unsafe_moves(fake_home):
    _legacy_profile(fake_home, "a", f"TRAILTRAINING_BASE_DIR={fake_home}/trailtraining-data\n")
    _legacy_profile(fake_home, "b", f"TRAILTRAINING_BASE_DIR={fake_home}/shared\n")
    _legacy_profile(fake_home, "c", f"TRAILTRAINING_BASE_DIR={fake_home}/shared/c\n")
    (fake_home / "trailtraining-data").mkdir()
    (fake_home / "shared" / "c").mkdir(parents=True)
    _new_profile(fake_home, "d")
    _legacy_profile(fake_home, "d")

    plan = migrate.build_plan()
    problems = {p.name: " ".join(p.problems) for p in plan.profiles}
    assert "whole" in problems["a"]
    assert "c's data" in problems["b"]
    assert problems["c"] == ""
    assert "already set up" in problems["d"]


def test_migrate_single_profile_without_data(fake_home):
    _legacy_profile(fake_home, "solo", "OPENROUTER_API_KEY=k\n")
    plan = migrate.build_plan(["solo"])
    assert plan.shared == {}  # one profile: nothing to share
    migrate.apply(plan)
    assert (fake_home / "TrailTraining" / "solo" / ".data").is_dir()
    assert (
        "OPENROUTER_API_KEY=k"
        in (fake_home / "TrailTraining" / "solo" / "settings.env").read_text()
    )


# --- commands ----------------------------------------------------------------------


def test_profiles_use_and_migrate_commands(fake_home, capsys, monkeypatch):
    from trailtraining.commands import tools_commands as tc

    _two_old_profiles(fake_home)
    tc.cmd_profiles(argparse.Namespace())
    assert "old layout" in capsys.readouterr().out

    tc.cmd_migrate(argparse.Namespace(dry_run=True, yes=False, only=None))
    assert "Dry run" in capsys.readouterr().out
    assert not (fake_home / "TrailTraining" / "me").exists()

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit):
        tc.cmd_migrate(argparse.Namespace(dry_run=False, yes=False, only=None))

    tc.cmd_migrate(argparse.Namespace(dry_run=False, yes=True, only=None))
    out = capsys.readouterr().out
    assert "Done" in out and "trailtraining use" in out

    tc.cmd_use(argparse.Namespace(name="mom"))
    tc.cmd_profiles(argparse.Namespace())
    out = capsys.readouterr().out
    assert "* mom" in out and "old layout" not in out


def test_run_for_all_profiles_runs_each_profile(fake_home, monkeypatch, capsys):
    from trailtraining.commands import tools_commands as tc

    _new_profile(fake_home, "me")
    _new_profile(fake_home, "mom")
    calls: list[list[str]] = []

    class Result:
        returncode = 0

    def fake_run(cmd, check, env):
        calls.append(cmd)
        return Result()

    monkeypatch.setattr("subprocess.run", fake_run)
    tc.run_for_all_profiles(["today", "--no-fetch"])
    assert [c[c.index("--profile") + 1] for c in calls] == ["me", "mom"]
    assert all(c[-2:] == ["today", "--no-fetch"] for c in calls)
    assert "===== mom =====" in capsys.readouterr().out

    Result.returncode = 1
    with pytest.raises(SystemExit):
        tc.run_for_all_profiles(["status"])


def test_today_all_passes_flags_through(fake_home, monkeypatch):
    from trailtraining.commands import insight_commands, tools_commands

    seen: list[list[str]] = []
    monkeypatch.setattr(tools_commands, "run_for_all_profiles", lambda cmd: seen.append(cmd))
    insight_commands.cmd_today(
        argparse.Namespace(all=True, no_fetch=True, quiet=True, notify=False, verbose=False)
    )
    assert seen == [["today", "--no-fetch", "--quiet"]]


def test_schedule_all_profiles_command():
    from trailtraining.shell_tools import schedule_command

    cmd = schedule_command("me", all_profiles=True)
    assert cmd[1:] == ["today", "--all", "--quiet", "--notify"]


def test_config_set_shared(fake_home, monkeypatch, capsys):
    from trailtraining import settings

    path = settings.set_value("me", "OPENROUTER_API_KEY", "sk-x", shared=True)
    assert path == fake_home / "TrailTraining" / "settings.env"
    sources = {row["key"]: row["source"] for row in settings.describe_settings("me")}
    assert sources["OPENROUTER_API_KEY"] == "shared"
    assert settings.unset_value("me", "OPENROUTER_API_KEY", shared=True)
