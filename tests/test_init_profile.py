from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from trailtraining.commands import common
from trailtraining.init_profile import quote_env_value, render_profile, run_init
from trailtraining.util.errors import ConfigError


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("TRAILTRAINING_HOME", raising=False)
    return tmp_path


def _answers(*values: str):
    it = iter(values)
    return lambda _prompt: next(it)


@pytest.mark.parametrize(
    "value",
    ["plain", 'has "double" quotes', "back\\slash", "it's # fine", "both ' and \" here"],
)
def test_quoted_values_round_trip_through_loader(value: str, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("TT_ROUNDTRIP", raising=False)
    env = tmp_path / "p.env"
    env.write_text(f"TT_ROUNDTRIP={quote_env_value(value)}\n", encoding="utf-8")

    common._load_env_file(env)

    assert os.environ["TT_ROUNDTRIP"] == value


def test_interactive_init_writes_private_profile(home: Path, capsys) -> None:
    inputs = _answers(
        "abc",  # invalid client id -> re-asked
        "12345",  # client id
        "intervals",  # provider
        "",  # athlete id -> default 0
        "250",  # invalid max HR -> re-asked
        "188",  # max HR
        "",  # resting HR -> skipped
        "heavy",  # invalid weight -> re-asked
        "68.5",  # weight
        "vegetarian",  # diet notes
        "50k trail on 2027-05-15",  # goal
        "",  # lifestyle notes
        "10",  # invalid plan days -> re-asked
        "28",
    )
    secrets = _answers("strava-secret", "ivals-key", "")  # no OpenRouter key

    path = run_init("me", input_fn=inputs, secret_fn=secrets, interactive=True)

    assert path == home / "TrailTraining" / "me" / "settings.env"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    text = path.read_text(encoding="utf-8")
    assert 'STRAVA_CLIENT_ID="12345"' in text
    assert 'INTERVALS_ATHLETE_ID="0"' in text
    assert 'TRAILTRAINING_PLAN_DAYS="28"' in text
    assert 'TRAILTRAINING_MAX_HR="188"' in text
    assert "TRAILTRAINING_RESTING_HR" not in text
    assert 'TRAILTRAINING_WEIGHT_KG="68.5"' in text
    assert 'TRAILTRAINING_DIET_NOTES="vegetarian"' in text
    assert "OPENROUTER_API_KEY" not in text  # skipped
    out = capsys.readouterr().out
    assert "trailtraining --profile me run-all-intervals" in out


def test_init_refuses_to_overwrite(home: Path) -> None:
    run_init("me", template=True)
    with pytest.raises(ConfigError, match="already exists"):
        run_init("me", template=True)
    run_init("me", template=True, force=True)


def test_template_parses_and_doctor_can_read_it(home: Path, monkeypatch) -> None:
    path = run_init("me", interactive=False)
    text = path.read_text(encoding="utf-8")
    assert "STRAVA_CLIENT_ID" in text and "OPENROUTER_API_KEY" in text

    # Register every key with monkeypatch so the loaded values don't leak into other tests.
    for line in text.splitlines():
        if line and not line.startswith("#") and "=" in line:
            monkeypatch.delenv(line.split("=", 1)[0].strip(), raising=False)
    common._load_env_file(path)
    assert os.environ["TRAILTRAINING_PLAN_DAYS"] == "7"


def test_render_profile_skips_empty_values() -> None:
    text = render_profile({"STRAVA_CLIENT_ID": "1", "OPENROUTER_API_KEY": ""})
    assert 'STRAVA_CLIENT_ID="1"' in text
    assert "OPENROUTER_API_KEY" not in text


def test_cli_version_flag(capsys) -> None:
    from trailtraining.commands.parser import build_parser

    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith("trailtraining ")


def test_init_skips_settings_already_shared(home: Path, capsys) -> None:
    shared = home / "TrailTraining" / "settings.env"
    shared.parent.mkdir(parents=True)
    shared.write_text("STRAVA_CLIENT_ID=1\nSTRAVA_CLIENT_SECRET=s\nOPENROUTER_API_KEY=k\n")
    (home / "TrailTraining" / "me").mkdir()
    (home / "TrailTraining" / "me" / "settings.env").write_text("")
    inputs = _answers("intervals", "i1", "", "", "", "", "", "", "")
    secrets = _answers("ivals-key")

    path = run_init("mom", input_fn=inputs, secret_fn=secrets, interactive=True)

    text = path.read_text()
    assert "STRAVA_CLIENT_ID" not in text and "OPENROUTER_API_KEY" not in text
    assert "INTERVALS_API_KEY" in text
    out = capsys.readouterr().out
    assert "using the one in the shared settings" in out
    assert "trailtraining use mom" in out
