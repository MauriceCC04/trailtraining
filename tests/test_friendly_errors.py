from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
import requests
from trailtraining.commands.parser import build_parser
from trailtraining.util.errors import ArtifactError, ExternalServiceError, MissingArtifactError


def _run_cli(argv: list[str]) -> int:
    from trailtraining.cli import main

    with pytest.raises(SystemExit) as exc:
        main(argv)
    return int(exc.value.code or 0)


@pytest.fixture
def isolated_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    for key in ("TRAILTRAINING_BASE_DIR", "TRAILTRAINING_PROFILE", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["forecast"], "run-all-intervals"),
        (["eval-coach"], "coach --prompt training-plan"),
        (["revise-plan"], "coach --prompt training-plan"),
        (["plan-to-ics", "--no-open"], "coach --prompt training-plan"),
    ],
)
def test_missing_inputs_give_one_line_error_and_hint(
    argv: list[str], expected: str, isolated_home: Path, capfd
) -> None:
    code = _run_cli(argv)

    err = capfd.readouterr().err
    assert code == 1
    assert "Traceback" not in err
    assert "Error:" in err and "Hint:" in err
    assert expected in err


def test_invalid_plan_reports_first_problem(tmp_path: Path) -> None:
    from trailtraining.contracts import TrainingPlanArtifact
    from trailtraining.util.state import PLAN_HINT, load_model_artifact

    bad = tmp_path / "plan.json"
    bad.write_text(json.dumps({"meta": {}}), encoding="utf-8")

    with pytest.raises(ArtifactError, match="plan.json is not a valid training plan"):
        load_model_artifact(bad, TrainingPlanArtifact, what="training plan", hint=PLAN_HINT)

    with pytest.raises(MissingArtifactError):
        load_model_artifact(
            tmp_path / "nope.json", TrainingPlanArtifact, what="training plan", hint=PLAN_HINT
        )


def test_revise_plan_without_report_points_to_eval(isolated_home: Path, tmp_path: Path, capfd):
    from tests._artifact_builders import make_training_plan_artifact

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(make_training_plan_artifact()), encoding="utf-8")

    code = _run_cli(["revise-plan", "--input", str(plan), "--report", str(tmp_path / "r.json")])

    err = capfd.readouterr().err
    assert code == 1
    assert "No evaluation report found" in err
    assert "eval-coach" in err


# --- doctor ------------------------------------------------------------------


def test_doctor_reports_all_sections_even_without_provider(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    for key in ("INTERVALS_API_KEY", "GARMIN_EMAIL", "GARMIN_PASSWORD", "STRAVA_CLIENT_ID"):
        monkeypatch.delenv(key, raising=False)
    code = _run_cli(["doctor"])

    out = capsys.readouterr().out
    assert code == 1
    for section in ("Profile", "Strava", "Wellness data", "AI coaching", "Your data", "Summary"):
        assert section in out
    assert "trailtraining init" in out  # suggested because the profile file is missing


def test_doctor_suggests_fetch_when_ready(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    profiles = isolated_home / ".trailtraining" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "me.env").write_text(
        "STRAVA_CLIENT_ID=1\nSTRAVA_CLIENT_SECRET=s\nINTERVALS_API_KEY=k\n", encoding="utf-8"
    )
    for key in ("STRAVA_CLIENT_ID", "STRAVA_CLIENT_SECRET", "INTERVALS_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STRAVA_REDIRECT_URI", "http://127.0.0.1:59321/authorization")

    code = _run_cli(["--profile", "me", "doctor"])

    out = capsys.readouterr().out
    assert code == 0
    assert "Next step:" in out
    assert "not needed" in out and "--profile me connect" not in out  # the key is enough
    assert "trailtraining --profile me run-all-intervals" in out


# --- HTTP retries ------------------------------------------------------------


class _FakeSession(requests.Session):
    def __init__(self, responses: list[Any]) -> None:
        super().__init__()
        self.responses = responses

    def request(self, *args: Any, **kwargs: Any) -> requests.Response:
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        resp = requests.Response()
        resp.status_code = item
        resp._content = b"nope"
        return resp


def test_retries_are_logged(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    from trailtraining.util import http_retry

    monkeypatch.setattr(http_retry.time, "sleep", lambda s: None)
    session = _FakeSession([429, requests.ConnectionError("down"), 200])

    with caplog.at_level(logging.WARNING):
        resp = http_retry.request_with_retry(session, "GET", "https://x", service_name="Strava")

    assert resp.status_code == 200
    assert "Strava: rate limited (HTTP 429); retrying in 1s (attempt 2 of 6)" in caplog.text
    assert "Strava: connection failed" in caplog.text


def test_auth_failure_uses_auth_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining.util import http_retry

    session = _FakeSession([401])
    with pytest.raises(ExternalServiceError) as exc:
        http_retry.request_with_retry(
            session, "GET", "https://x", service_name="Strava", auth_hint="Run auth-strava --force."
        )
    assert "refused access (HTTP 401)" in exc.value.message
    assert exc.value.hint and exc.value.hint.startswith("Run auth-strava --force.")


def test_rate_limit_exhaustion_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    from trailtraining.util import http_retry

    monkeypatch.setattr(http_retry.time, "sleep", lambda s: None)
    session = _FakeSession([429, 429])
    with pytest.raises(ExternalServiceError, match="rate limit"):
        http_retry.request_with_retry(session, "GET", "https://x", max_retries=2)


def test_parser_has_init_and_plan_start() -> None:
    args = build_parser().parse_args(["coach", "--plan-start", "today"])
    assert args.plan_start == "today"
    args = build_parser().parse_args(["init", "--template"])
    assert args.template is True


def test_bad_plan_start_is_rejected_by_the_parser(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["coach", "--plan-start", "next-week"])
    assert exc.value.code == 2
    assert "Invalid plan start date" in capsys.readouterr().err


def test_forecast_summary_is_readable(capsys) -> None:
    from trailtraining.commands.pipeline_commands import print_forecast_summary

    print_forecast_summary(
        {
            "result": {
                "date": "2026-12-20",
                "readiness": {"score": 62.0, "status": "steady"},
                "overreach_risk": {"score": 35.0, "level": "low"},
                "inputs": {
                    "training_load_7d_hours": 6.25,
                    "training_load_rolling7_mean_hours": 5.5,
                    "training_load_rolling7_std_hours": 0.8,
                    "atl_load_hours": 0.9,
                    "ctl_load_hours": 0.8,
                    "tsb_load_hours": -0.1,
                    "recovery_capability_label": "I have load + sleep",
                },
                "drivers": {"readiness": ["sleep below baseline"], "overreach_risk": []},
            }
        }
    )
    out = capsys.readouterr().out
    assert "Readiness: 62/100 (steady)   Overreach risk: 35/100 (low)   as of 2026-12-20" in out
    assert "7-day load: 6.2 effort-h (typical week 5.5 ± 0.8)" in out
    assert "Readiness drivers: sleep below baseline" in out
    assert "{" not in out
