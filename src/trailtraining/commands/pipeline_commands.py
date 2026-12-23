from __future__ import annotations

import argparse
from typing import Any

from trailtraining.commands.common import _run


def cmd_connect(args: argparse.Namespace) -> None:
    from trailtraining.connect import run_connect

    _run(
        lambda: run_connect(
            getattr(args, "profile", None) or "default",
            force=getattr(args, "force", False),
            open_browser=not getattr(args, "no_browser", False),
        )
    )


def cmd_auth_strava(args: argparse.Namespace) -> None:
    from trailtraining.pipelines import strava

    _run(
        lambda: strava.auth_main(
            force=getattr(args, "force", False),
            open_browser=not getattr(args, "no_browser", False),
        )
    )


def cmd_fetch_strava(args: argparse.Namespace) -> None:
    from trailtraining.pipelines import strava

    _run(strava.main)


def cmd_fetch_garmin(args: argparse.Namespace) -> None:
    from trailtraining.pipelines import garmin

    _run(garmin.main)


def cmd_combine(args: argparse.Namespace) -> None:
    from trailtraining.data import combine

    _run(combine.main)


def cmd_run_all(args: argparse.Namespace) -> None:
    from trailtraining.pipelines import run_all

    _run(
        lambda: run_all.main(
            clean=getattr(args, "clean", False),
            clean_processing=getattr(args, "clean_processing", False),
            clean_prompting=getattr(args, "clean_prompting", False),
            wellness_provider=getattr(args, "wellness_provider", None),
        )
    )


def cmd_fetch_intervals(args: argparse.Namespace) -> None:
    from trailtraining.pipelines import intervals

    _run(
        lambda: intervals.main(
            oldest=getattr(args, "oldest", None),
            newest=getattr(args, "newest", None),
        )
    )


def cmd_run_all_intervals(args: argparse.Namespace) -> None:
    from trailtraining.pipelines import run_all_intervals

    _run(
        lambda: run_all_intervals.main(
            clean=getattr(args, "clean", False),
            clean_processing=getattr(args, "clean_processing", False),
            clean_prompting=getattr(args, "clean_prompting", False),
        )
    )


def cmd_init(args: argparse.Namespace) -> None:
    from trailtraining.init_profile import check_intervals, run_init

    def _inner() -> None:
        run_init(
            getattr(args, "profile", None) or "default",
            force=getattr(args, "force", False),
            template=getattr(args, "template", False),
            check=check_intervals,
        )

    _run(_inner)


def cmd_doctor(args: argparse.Namespace) -> None:
    from trailtraining import doctor

    _run(doctor.main)


def _fmt_num(value: Any, digits: int = 1) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}" if digits else str(round(value))
    return "n/a"


def print_forecast_summary(payload: dict[str, Any]) -> None:
    """Readable summary of a readiness_and_risk_forecast.json payload."""
    result = payload.get("result") or {}
    readiness = result.get("readiness") or {}
    risk = result.get("overreach_risk") or {}
    inputs = result.get("inputs") or {}
    drivers = result.get("drivers") or {}

    print(
        f"Readiness: {_fmt_num(readiness.get('score'), 0)}/100 ({readiness.get('status', '?')})"
        f"   Overreach risk: {_fmt_num(risk.get('score'), 0)}/100 ({risk.get('level', '?')})"
        f"   as of {result.get('date', '?')}"
    )

    load7 = inputs.get("training_load_7d_hours")
    base = inputs.get("training_load_rolling7_mean_hours")
    base_std = inputs.get("training_load_rolling7_std_hours")
    line = f"7-day load: {_fmt_num(load7)} effort-h"
    if isinstance(base, (int, float)):
        line += f" (typical week {_fmt_num(base)}"
        line += f" ± {_fmt_num(base_std)})" if isinstance(base_std, (int, float)) else ")"
    if isinstance(inputs.get("atl_load_hours"), (int, float)):
        line += (
            f"   fatigue (ATL) {_fmt_num(inputs.get('atl_load_hours'), 2)}"
            f" · fitness (CTL) {_fmt_num(inputs.get('ctl_load_hours'), 2)}"
            f" · form (TSB) {_fmt_num(inputs.get('tsb_load_hours'), 2)}"
        )
    print(line)

    label = inputs.get("recovery_capability_label")
    if label:
        print(f"Recovery data: {label}")
    for title, key in (("Readiness drivers", "readiness"), ("Risk drivers", "overreach_risk")):
        items = [str(x) for x in (drivers.get(key) or []) if str(x).strip()]
        if items:
            print(f"{title}: " + "; ".join(items[:3]))


def cmd_forecast(args: argparse.Namespace) -> None:
    from trailtraining.forecast.forecast import run_forecasts

    def _inner() -> None:
        result = run_forecasts(input_dir=args.input, output_path=args.output)
        print_forecast_summary(result["result"])
        print(f"[Saved] {result['saved']} (full details)")

    _run(_inner)


def cmd_plan_to_ics(args: argparse.Namespace) -> None:
    import subprocess
    import sys

    from trailtraining import config
    from trailtraining.ics_export import export_plan_to_ics

    def _inner() -> None:
        from trailtraining.home import reports_dir

        prompting_dir = getattr(args, "input", None) or config.prompting_directory()
        output = getattr(args, "output", None)
        if not output:
            reports_dir().mkdir(parents=True, exist_ok=True)
            output = str(reports_dir() / "training-plan.ics")
        plan_path, ics_path = export_plan_to_ics(
            prompting_dir,
            output_path=output,
            start_hour=getattr(args, "start_hour", 7),
            timezone_id=getattr(args, "timezone_id", None),
            include_fueling=not getattr(args, "no_fuel", False),
        )
        print(f"[Read]  {plan_path}")
        print(f"[Saved] {ics_path}")

        if not getattr(args, "no_open", False) and sys.platform == "darwin":
            subprocess.run(["open", str(ics_path)], check=False)
            print("[Opened] Calendar.app — accept the import prompt to add events.")

    _run(_inner)
