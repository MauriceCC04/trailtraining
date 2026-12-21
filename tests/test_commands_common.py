import logging
from pathlib import Path

import pytest
from trailtraining.commands import common


def test_run_passes_through_success_and_system_exit():
    common._run(lambda: None)

    with pytest.raises(SystemExit) as exc:
        common._run(lambda: (_ for _ in ()).throw(SystemExit(3)))
    assert exc.value.code == 3


def test_run_reports_unhandled_exception_without_traceback(caplog, capfd):
    with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as exc:
        common._run(lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    assert exc.value.code == 1
    err = capfd.readouterr().err
    assert "Error: unexpected RuntimeError: boom" in err
    assert "--log-level DEBUG" in err
    assert "Traceback" not in err
    # The traceback is still available at DEBUG level.
    assert "Unhandled error" in caplog.text


def test_run_handles_ctrl_c(capfd):
    def interrupted() -> None:
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as exc:
        common._run(interrupted)

    assert exc.value.code == 130
    assert "Cancelled." in capfd.readouterr().err


def test_run_formats_trailtraining_errors(capfd):
    from trailtraining.util.errors import ConfigError

    with pytest.raises(SystemExit) as exc:
        common._run(
            lambda: (_ for _ in ()).throw(
                ConfigError(message="bad config", hint="set ENV", exit_code=2)
            )
        )

    assert exc.value.code == 2
    err = capfd.readouterr().err
    assert "Error: bad config" in err
    assert "Hint: set ENV" in err


def test_env_truthy_and_load_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("TT_FLAG", raising=False)
    assert common._env_truthy("TT_FLAG", default=True) is True

    monkeypatch.setenv("TT_FLAG", "off")
    assert common._env_truthy("TT_FLAG", default=True) is False

    env_path = tmp_path / "profile.env"
    env_path.write_text(
        "\n".join(
            [
                "# comment",
                "FOO=bar",
                'QUOTED="value"',
                "SINGLE='value2'",
                "EMPTY_KEY=",
                "EXISTING=from-file",
                "not-an-env-line",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("EXISTING", "keep-me")

    common._load_env_file(env_path)

    assert common.os.environ["FOO"] == "bar"
    assert common.os.environ["QUOTED"] == "value"
    assert common.os.environ["SINGLE"] == "value2"
    assert common.os.environ["EMPTY_KEY"] == ""
    assert common.os.environ["EXISTING"] == "keep-me"


def test_apply_profile_sets_profile_and_default_base_dir(monkeypatch, tmp_path):
    loaded: list[Path] = []

    monkeypatch.setattr(common, "_load_env_file", lambda path: loaded.append(path))
    monkeypatch.setattr(common.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path / "TrailTraining"))
    monkeypatch.delenv("TRAILTRAINING_BASE_DIR", raising=False)

    profile = common.apply_profile("  athlete  ")

    root = tmp_path / "TrailTraining"
    assert profile == "athlete"
    assert common.os.environ["TRAILTRAINING_PROFILE"] == "athlete"
    assert loaded == [root / "athlete" / "settings.env", root / "settings.env"]
    assert common.os.environ["TRAILTRAINING_BASE_DIR"] == str(root / "athlete" / ".data")


def test_apply_profile_keeps_old_layout_until_migrated(monkeypatch, tmp_path):
    loaded: list[Path] = []
    legacy = tmp_path / ".trailtraining" / "profiles" / "athlete.env"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("X=1\n")

    monkeypatch.setattr(common, "_load_env_file", lambda path: loaded.append(path))
    monkeypatch.setattr(common.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path / "TrailTraining"))
    monkeypatch.delenv("TRAILTRAINING_BASE_DIR", raising=False)

    common.apply_profile("athlete")

    assert loaded[0] == legacy
    assert common.os.environ["TRAILTRAINING_BASE_DIR"] == str(
        tmp_path / "trailtraining-data" / "athlete"
    )


@pytest.mark.parametrize(
    ("line_value", "expected"),
    [
        ('"28"   # 7, 14, 21, or 28', "28"),
        ("'value' # trailing comment", "value"),
        ("bare value # comment", "bare value"),
        ("abc#def", "abc#def"),
        ('"has # inside"', "has # inside"),
        ('"escaped \\" quote"', 'escaped " quote'),
        ("", ""),
        ('"unterminated', "unterminated"),
    ],
)
def test_parse_env_value_handles_quotes_and_inline_comments(line_value, expected):
    assert common._parse_env_value(line_value) == expected


def test_load_env_file_supports_export_prefix_and_readme_example(monkeypatch, tmp_path):
    for key in ("TT_PLAN_DAYS", "TT_EXPORTED"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("export TT_EXPORTED", raising=False)

    env_path = tmp_path / "profile.env"
    env_path.write_text(
        'TT_PLAN_DAYS="28"   # 7, 14, 21, or 28\nexport TT_EXPORTED=yes\n',
        encoding="utf-8",
    )

    common._load_env_file(env_path)

    assert common.os.environ["TT_PLAN_DAYS"] == "28"
    assert common.os.environ["TT_EXPORTED"] == "yes"
    assert "export TT_EXPORTED" not in common.os.environ


def test_profile_env_values_reach_parser_defaults(monkeypatch, tmp_path):
    """Values in the profile .env must be visible when CLI option defaults are built."""
    from trailtraining import cli
    from trailtraining.commands.parser import build_parser

    profiles = tmp_path / ".trailtraining" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "alice.env").write_text(
        "TRAILTRAINING_MAX_RAMP_PCT=5\nTRAILTRAINING_MAX_CONSEC_HARD=1\n", encoding="utf-8"
    )
    monkeypatch.setattr(common.Path, "home", classmethod(lambda cls: tmp_path))
    for key in (
        "TRAILTRAINING_MAX_RAMP_PCT",
        "TRAILTRAINING_MAX_CONSEC_HARD",
        "TRAILTRAINING_PROFILE",
        "TRAILTRAINING_BASE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    cli._preload_profile(["--profile", "alice", "eval-coach"])
    args = build_parser().parse_args(["--profile", "alice", "eval-coach"])

    assert args.max_ramp_pct == 5.0
    assert args.max_consecutive_hard == 1


def test_parser_tolerates_bad_numeric_env(monkeypatch):
    from trailtraining.commands.parser import build_parser

    monkeypatch.setenv("TRAILTRAINING_MAX_RAMP_PCT", "ten")
    monkeypatch.setenv("TRAILTRAINING_MAX_CONSEC_HARD", "two")

    args = build_parser().parse_args(["eval-coach"])

    assert args.max_ramp_pct == 10.0
    assert args.max_consecutive_hard == 2
