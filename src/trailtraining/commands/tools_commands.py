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
    if getattr(args, "all", False):
        _run(lambda: run_for_all_profiles(["report", *(["--no-open"] if args.no_open else [])]))
        return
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
        from trailtraining.home import reports_dir

        out = (
            Path(args.output).expanduser()
            if getattr(args, "output", None)
            else reports_dir() / "report.html"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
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
                profile,
                args.key,
                args.value,
                allow_unknown=getattr(args, "force", False),
                shared=getattr(args, "shared", False),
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
            shared = getattr(args, "shared", False)
            removed = settings.unset_value(profile, args.key, shared=shared)
            where = settings.shared_path() if shared else settings.profile_path(profile)
            print(
                f"Removed {args.key.upper()} from {where}"
                if removed
                else f"{args.key.upper()} was not set in the profile file."
            )
            return

        rows = settings.describe_settings(profile)
        if getattr(args, "json", False):
            print(json.dumps(rows, indent=2))
            return
        print(f"Profile '{profile}': {settings.profile_path(profile)}")
        if settings.shared_path().exists():
            print(f"Shared settings: {settings.shared_path()}")
        group = None
        for row in rows:
            if row["group"] != group:
                group = row["group"]
                print(f"\n{group}")
            value = row["value"] or "-"
            print(f"  {row['key']:<32} {value:<34} ({row['source']})")
        print("\nChange a value: trailtraining config set KEY VALUE  (--shared for every profile)")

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
            print(
                install_schedule(
                    profile,
                    args.time,
                    log_dir=Path(config.base_dir()) / "logs",
                    all_profiles=getattr(args, "all", False),
                )
            )
            print(
                "Each run updates your data and saves the brief to Reports/today.txt "
                "(with a desktop notification)."
            )
        elif action == "remove":
            print(remove_schedule("all" if getattr(args, "all", False) else profile))
        else:
            status = schedule_status(profile)
            everyone = schedule_status("all")
            if everyone:
                print(f"Everyone: {everyone}")
                if not status:
                    return
            print(
                status
                or "No daily sync scheduled. Add one: trailtraining schedule install --time 06:30"
            )

    _run(_inner)


# --- profiles / use / open / migrate / --all ------------------------------------


def run_for_all_profiles(command: list[str]) -> None:
    """Run a command once per profile, each in its own process (settings stay separate)."""
    import subprocess

    from trailtraining import home
    from trailtraining.commands.common import environment_for_other_profile

    profiles = home.list_profiles()
    if not profiles:
        print("No profiles yet. Create one with `trailtraining --profile <name> init`.")
        return
    env = environment_for_other_profile()
    failures = 0
    for i, info in enumerate(profiles):
        if i:
            print()
        print(f"===== {info.name} =====", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "trailtraining.cli", "--profile", info.name, *command],
            check=False,
            env=env,
        )
        failures += result.returncode != 0
    if failures:
        raise SystemExit(1)


def cmd_profiles(args: argparse.Namespace) -> None:
    from trailtraining import home

    def _inner() -> None:
        profiles = home.list_profiles()
        active = home.read_active_profile()
        if not profiles:
            print("No profiles yet. Create one with `trailtraining --profile <name> init`.")
            return
        print(f"Profiles in {home.home_root()}:")
        for p in profiles:
            marker = "*" if p.name == active else " "
            note = "" if p.layout == "new" else "  (old layout: run `trailtraining migrate`)"
            print(
                f" {marker} {p.name:<16} {p.settings.parent if p.layout == 'new' else p.settings}{note}"
            )
        if active:
            print("\n* = active (`trailtraining use <name>` to switch)")
        elif len(profiles) > 1:
            print("\nPick the one commands use by default: trailtraining use <name>")

    _run(_inner)


def cmd_use(args: argparse.Namespace) -> None:
    from trailtraining import home

    def _inner() -> None:
        home.set_active_profile(args.name)
        print(f"Commands now use '{args.name}' unless you pass --profile.")

    _run(_inner)


def cmd_open(args: argparse.Namespace) -> None:
    import shutil
    import subprocess

    from trailtraining import config, home

    def _inner() -> None:
        what = getattr(args, "what", "reports") or "reports"
        profile = _profile()
        target = {
            "reports": home.reports_dir(profile),
            "data": Path(config.base_dir()),
            "settings": home.settings_file(profile).parent,
            "home": home.home_root(),
        }[what]
        target.mkdir(parents=True, exist_ok=True)
        opener = (
            "open" if sys.platform == "darwin" else "xdg-open" if shutil.which("xdg-open") else None
        )
        if opener:
            subprocess.run([opener, str(target)], check=False)
        print(target)

    _run(_inner)


def cmd_migrate(args: argparse.Namespace) -> None:
    from trailtraining import home, migrate

    def _inner() -> None:
        names = [args.only] if getattr(args, "only", None) else None
        plan = migrate.build_plan(names)
        print(migrate.describe(plan))
        if not plan.actionable or getattr(args, "dry_run", False):
            if plan.actionable:
                print("\nDry run: nothing was changed. Run `trailtraining migrate` to do it.")
            return
        if not getattr(args, "yes", False):
            if not sys.stdin.isatty():
                print("\nAdd --yes to run without a prompt.")
                raise SystemExit(1)
            answer = input("\nMove these now? [y/N] ").strip().lower()
            if answer not in {"y", "yes"}:
                print("Nothing changed.")
                return
        for line in migrate.apply(plan):
            print(f"✅ {line}")
        print(f"\nDone. Everything now lives in {home.home_root()}.")
        if len(plan.actionable) > 1 and not home.read_active_profile():
            print("Pick who commands use by default: trailtraining use <name>")
        print("Check with: trailtraining doctor")

    _run(_inner)
