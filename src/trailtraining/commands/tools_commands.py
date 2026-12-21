"""report, usage, config, completion and schedule commands."""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from pathlib import Path

from trailtraining.commands.common import _run
from trailtraining.commands.insight_commands import (
    _goal,
    _prompting_dir,
    build_and_save_status,
    load_combined,
)


def _profile() -> str:
    return os.getenv("TRAILTRAINING_PROFILE", "default")


def cmd_report(args: argparse.Namespace) -> None:
    from trailtraining.analysis.adherence import load_latest_plan
    from trailtraining.forecast.forecast import run_forecasts
    from trailtraining.nutrition.targets import build_nutrition_targets
    from trailtraining.report.html import build_report_html
    from trailtraining.util.state import atomic_write_text

    def _inner() -> None:
        prompting_dir = _prompting_dir()
        combined = load_combined(prompting_dir)
        status = build_and_save_status(prompting_dir)
        forecast = run_forecasts(input_dir=str(prompting_dir), output_path=None)["result"]
        plan = load_latest_plan(prompting_dir)
        nutrition = build_nutrition_targets(plan, combined, goal=_goal())
        page = build_report_html(
            status,
            combined,
            forecast=forecast,
            nutrition=nutrition,
            plan=plan,
            title=f"TrailTraining report ({_profile()})",
        )
        out = (
            Path(args.output).expanduser()
            if getattr(args, "output", None)
            else prompting_dir / "report.html"
        )
        atomic_write_text(out, page)
        print(f"[Saved] {out}")
        if not getattr(args, "no_open", False):
            webbrowser.open(out.resolve().as_uri())

    _run(_inner)


def cmd_usage(args: argparse.Namespace) -> None:
    from trailtraining.llm.usage import format_summary, log_path, usage_report

    def _inner() -> None:
        days = int(getattr(args, "days", 30) or 30)
        report = usage_report(days)
        if getattr(args, "json", False):
            print(json.dumps(report, indent=2))
            return
        total = report["total"]
        if not total["calls"]:
            print(f"No AI calls recorded in the last {days} days ({log_path()}).")
            return
        print(f"AI usage, last {days} days: {format_summary(total)}")
        print("\nBy command:")
        for name, summary in report["by_command"].items():
            print(f"  {name:<20} {format_summary(summary)}")
        print("\nBy model:")
        for name, summary in report["by_model"].items():
            print(f"  {name:<34} {format_summary(summary)}")
        if total.get("cost_usd") is None:
            print("\nCosts appear when OpenRouter includes them in its responses.")

    _run(_inner)


def cmd_config(args: argparse.Namespace) -> None:
    from trailtraining import settings

    def _inner() -> None:
        profile = _profile()
        action = getattr(args, "config_action", None) or "show"
        if action == "path":
            print(settings.profile_path(profile))
            return
        if action == "set":
            path = settings.set_value(
                profile, args.key, args.value, allow_unknown=getattr(args, "force", False)
            )
            shown = (
                settings.mask(args.value)
                if settings.BY_KEY.get(args.key.upper(), None)
                and settings.BY_KEY[args.key.upper()].secret
                else args.value
            )
            print(f"Set {args.key.upper()}={shown} in {path}")
            return
        if action == "unset":
            removed = settings.unset_value(profile, args.key)
            print(
                f"Removed {args.key.upper()} from {settings.profile_path(profile)}"
                if removed
                else f"{args.key.upper()} was not set in the profile file."
            )
            return

        rows = settings.describe_settings(profile)
        if getattr(args, "json", False):
            print(json.dumps(rows, indent=2))
            return
        print(f"Profile '{profile}': {settings.profile_path(profile)}")
        group = None
        for row in rows:
            if row["group"] != group:
                group = row["group"]
                print(f"\n{group}")
            value = row["value"] or "-"
            print(f"  {row['key']:<32} {value:<34} ({row['source']})")
        print("\nChange a value: trailtraining config set KEY VALUE")

    _run(_inner)


def cmd_completion(args: argparse.Namespace) -> None:
    from trailtraining.commands.parser import build_parser
    from trailtraining.shell_tools import INSTALL_HINTS, completion_script

    def _inner() -> None:
        shell = args.shell
        sys.stdout.write(completion_script(shell, build_parser()))
        if sys.stdout.isatty():
            print(f"\n# To enable it permanently:\n#   {INSTALL_HINTS[shell]}")

    _run(_inner)


def cmd_schedule(args: argparse.Namespace) -> None:
    from trailtraining import config
    from trailtraining.shell_tools import install_schedule, remove_schedule, schedule_status

    def _inner() -> None:
        profile = _profile()
        action = getattr(args, "schedule_action", None) or "status"
        if action == "install":
            print(install_schedule(profile, args.time, log_dir=Path(config.base_dir()) / "logs"))
            print(
                "Each run updates your data and saves the brief to today.txt "
                "(with a desktop notification)."
            )
        elif action == "remove":
            print(remove_schedule(profile))
        else:
            status = schedule_status(profile)
            print(
                status
                or "No daily sync scheduled. Add one: trailtraining schedule install --time 06:30"
            )

    _run(_inner)
