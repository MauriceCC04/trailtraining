import argparse

import trailtraining
import trailtraining.commands.pipeline_commands as pc
import trailtraining.data as data_pkg
import trailtraining.forecast as forecast_pkg
import trailtraining.pipelines as pipelines_pkg

from tests.helpers import install_module


def test_pipeline_commands_delegate_to_underlying_modules(monkeypatch):
    calls = []

    monkeypatch.setattr(pc, "_run", lambda func: func())

    install_module(
        monkeypatch,
        pipelines_pkg,
        "trailtraining.pipelines.strava",
        "strava",
        auth_main=lambda force=False, open_browser=True: calls.append(("auth_strava", force)),
        main=lambda: calls.append(("fetch_strava", None)),
    )
    install_module(
        monkeypatch,
        pipelines_pkg,
        "trailtraining.pipelines.garmin",
        "garmin",
        main=lambda: calls.append(("fetch_garmin", None)),
    )
    install_module(
        monkeypatch,
        data_pkg,
        "trailtraining.data.combine",
        "combine",
        main=lambda: calls.append(("combine", None)),
    )
    install_module(
        monkeypatch,
        pipelines_pkg,
        "trailtraining.pipelines.run_all",
        "run_all",
        main=lambda **kwargs: calls.append(("run_all", kwargs)),
    )
    install_module(
        monkeypatch,
        pipelines_pkg,
        "trailtraining.pipelines.intervals",
        "intervals",
        main=lambda **kwargs: calls.append(("fetch_intervals", kwargs)),
    )
    install_module(
        monkeypatch,
        pipelines_pkg,
        "trailtraining.pipelines.run_all_intervals",
        "run_all_intervals",
        main=lambda **kwargs: calls.append(("run_all_intervals", kwargs)),
    )
    install_module(
        monkeypatch,
        trailtraining,
        "trailtraining.doctor",
        "doctor",
        main=lambda: calls.append(("doctor", None)),
    )

    pc.cmd_auth_strava(argparse.Namespace(force=True))
    pc.cmd_fetch_strava(argparse.Namespace())
    pc.cmd_fetch_garmin(argparse.Namespace())
    pc.cmd_combine(argparse.Namespace())
    pc.cmd_run_all(
        argparse.Namespace(
            clean=True,
            clean_processing=False,
            clean_prompting=True,
            wellness_provider="intervals",
        )
    )
    pc.cmd_fetch_intervals(argparse.Namespace(oldest="2026-01-01", newest="2026-01-31"))
    pc.cmd_run_all_intervals(
        argparse.Namespace(clean=False, clean_processing=True, clean_prompting=False)
    )
    pc.cmd_doctor(argparse.Namespace())

    assert calls == [
        ("auth_strava", True),
        ("fetch_strava", None),
        ("fetch_garmin", None),
        ("combine", None),
        (
            "run_all",
            {
                "clean": True,
                "clean_processing": False,
                "clean_prompting": True,
                "wellness_provider": "intervals",
            },
        ),
        ("fetch_intervals", {"oldest": "2026-01-01", "newest": "2026-01-31"}),
        (
            "run_all_intervals",
            {
                "clean": False,
                "clean_processing": True,
                "clean_prompting": False,
            },
        ),
        ("doctor", None),
    ]


def test_forecast_command_prints_saved_path_and_result(monkeypatch, capsys):
    monkeypatch.setattr(pc, "_run", lambda func: func())
    install_module(
        monkeypatch,
        forecast_pkg,
        "trailtraining.forecast.forecast",
        "forecast",
        run_forecasts=lambda input_dir, output_path: {
            "saved": output_path,
            "result": {
                "result": {
                    "date": f"as-of-{input_dir}",
                    "readiness": {"score": 70.0, "status": "steady"},
                    "overreach_risk": {"score": 20.0, "level": "low"},
                    "inputs": {},
                    "drivers": {},
                }
            },
        },
    )

    pc.cmd_forecast(argparse.Namespace(input="in-dir", output="out.json"))

    out = capsys.readouterr().out
    assert "[Saved] out.json" in out
    assert "Readiness: 70/100 (steady)" in out
    assert "as of as-of-in-dir" in out
