"""status, today and fuel: deterministic insight commands (no AI unless asked)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

from trailtraining.commands.common import _run


def _profile_cmd() -> str:
    profile = os.getenv("TRAILTRAINING_PROFILE", "default")
    return "trailtraining" if profile == "default" else f"trailtraining --profile {profile}"


def _prompting_dir() -> Path:
    from trailtraining import config

    return Path(config.current().paths.prompting_directory)


def load_combined(prompting_dir: Path) -> list[dict[str, Any]]:
    from trailtraining.util.errors import MissingArtifactError
    from trailtraining.util.state import load_json

    path = prompting_dir / "combined_summary.json"
    data = load_json(path, default=None)
    if not isinstance(data, list) or not data:
        raise MissingArtifactError(
            message=f"No training data found at {path}",
            hint=f"Run `{_profile_cmd()} run-all-intervals` (or `run-all`) first.",
        )
    return data


def _goal() -> str:
    """Empty means "the profile's goals" (goals.json, else TRAILTRAINING_PRIMARY_GOAL)."""
    return ""


# --- status -------------------------------------------------------------------


def build_and_save_status(prompting_dir: Path, *, weeks: int = 12) -> dict[str, Any]:
    from trailtraining.analysis.adherence import load_latest_plan
    from trailtraining.analysis.status import build_status_report
    from trailtraining.util.state import save_json

    combined = load_combined(prompting_dir)
    report = build_status_report(
        combined, plan=load_latest_plan(prompting_dir), goal=_goal(), weeks=max(weeks, 4)
    )
    save_json(prompting_dir / "status_report.json", report, compact=False)
    return report


def cmd_status(args: argparse.Namespace) -> None:
    if getattr(args, "all", False):
        from trailtraining.commands.tools_commands import run_for_all_profiles

        _run(lambda: run_for_all_profiles(["status", "--weeks", str(args.weeks)]))
        return
    from trailtraining.analysis.render import render_status_text

    def _inner() -> None:
        prompting_dir = _prompting_dir()
        weeks = int(getattr(args, "weeks", 8) or 8)
        report = build_and_save_status(prompting_dir, weeks=max(weeks, 12))
        if getattr(args, "json", False):
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return
        from trailtraining.home import publish_report

        text = render_status_text(report, weeks=weeks)
        print(text)
        print(f"\n[Report] {publish_report('status.txt', text=text + chr(10))}")
        if getattr(args, "explain", False):
            _explain_with_coach(args)

    _run(_inner)


def _explain_with_coach(args: argparse.Namespace) -> None:
    from trailtraining.llm.coach import CoachConfig, run_coach_brief

    base = CoachConfig.from_env()
    model = getattr(args, "model", None) or base.model
    print("\nAsking the AI coach to interpret this (recovery-status)...\n")
    text, out_path = run_coach_brief(
        prompt="recovery-status",
        cfg=CoachConfig(
            model=model,
            reasoning_effort=base.reasoning_effort,
            verbosity=base.verbosity,
            days=base.days,
            max_chars=base.max_chars,
            temperature=base.temperature,
            style=base.style,
            primary_goal=base.primary_goal,
            plan_days=base.plan_days,
            lifestyle_notes=base.lifestyle_notes,
        ),
    )
    print(text)
    if out_path:
        print(f"\n[Saved] {out_path}")


# --- fuel ---------------------------------------------------------------------


def _render_fuel(targets: dict[str, Any], show_days: int) -> str:
    from trailtraining.nutrition.targets import fueling_details

    weight = targets.get("weight_kg")
    lines = [
        "Fueling targets"
        + (
            f" (weight {weight:g} kg from {targets['weight_source']})"
            if weight
            else " (no weight: set TRAILTRAINING_WEIGHT_KG for grams)"
        )
    ]
    if targets.get("diet_notes"):
        lines.append(f"Diet notes: {targets['diet_notes']}")
    days = targets.get("days") or []
    if not days:
        lines.append(
            f"\nNo upcoming plan days. Run `{_profile_cmd()} coach --prompt training-plan` "
            "for day-by-day targets."
        )
    for day in days[:show_days]:
        title = (
            "Rest day"
            if day["band"] == "rest"
            else f"{day['session_type']} {day['duration_minutes']} min"
        )
        lines.append(f"\n{day['date']} - {title}")
        lines.extend(f"  {line}" for line in fueling_details(day))

    race = targets.get("race_fueling")
    if race:
        lines.append(f"\n{race.get('name') or 'Race'} {race['race_date']}")
        hours = race.get("expected_hours")
        if hours:
            lines.append(f"  Expected time: ~{hours:g} h ({race['expected_hours_source']})")
        if race.get("during_carbs_g_per_h"):
            lo, hi = race["during_carbs_g_per_h"]
            total = race.get("total_carbs_g")
            lines.append(
                f"  During: {lo}-{hi} g carbs/h"
                + (f" (~{total[0]}-{total[1]} g in total)" if total else "")
            )
        lines.append(f"  Before: {race['carb_loading']}")
        lines.append(f"  For a full race plan: `{_profile_cmd()} coach --prompt race-fueling`")
    lines.append("\n" + " ".join(targets.get("safety") or []))
    return "\n".join(lines) + "\n"


def cmd_fuel(args: argparse.Namespace) -> None:
    from trailtraining.analysis.adherence import load_latest_plan
    from trailtraining.home import publish_report
    from trailtraining.nutrition.targets import build_nutrition_targets
    from trailtraining.util.state import save_json

    def _inner() -> None:
        prompting_dir = _prompting_dir()
        combined = load_combined(prompting_dir)
        targets = build_nutrition_targets(load_latest_plan(prompting_dir), combined, goal=_goal())
        save_json(prompting_dir / "nutrition_targets.json", targets, compact=False)
        if getattr(args, "json", False):
            print(json.dumps(targets, indent=2, ensure_ascii=False))
            return
        text = _render_fuel(targets, int(getattr(args, "days", 7) or 7))
        print(text, end="")
        print(f"\n[Report] {publish_report('fueling.txt', text=text)}")
        print(f"Meal plan with grocery list: `{_profile_cmd()} coach --prompt meal-plan`")

    _run(_inner)


# --- today --------------------------------------------------------------------


def _fetch_latest(verbose: bool) -> Optional[str]:
    """Run the data pipeline for the configured provider. Returns a warning or None."""
    from trailtraining import activity_source
    from trailtraining.data.strava import default_token_path
    from trailtraining.pipelines.strava import NO_SIGN_IN_ENV
    from trailtraining.providers import resolve_wellness_provider
    from trailtraining.util.errors import TrailTrainingError

    if activity_source.resolve().name == "strava" and not default_token_path().exists():
        # Never start an interactive browser sign-in from `today` (it may run on a schedule).
        return (
            "No source of activities yet: add an Intervals.icu key with "
            f"`{_profile_cmd()} config set INTERVALS_API_KEY ...`, or connect Strava with "
            f"`{_profile_cmd()} connect`. Showing saved data."
        )

    buffer = io.StringIO()
    target = sys.stdout if verbose else buffer
    previous = os.environ.get(NO_SIGN_IN_ENV)
    os.environ[NO_SIGN_IN_ENV] = "1"
    try:
        provider = resolve_wellness_provider().provider
        with contextlib.redirect_stdout(target):
            if provider == "intervals":
                from trailtraining.pipelines import run_all_intervals

                run_all_intervals.main()
            else:
                from trailtraining.pipelines import run_all

                run_all.main(wellness_provider=provider)
    except TrailTrainingError as err:
        text = f"Couldn't fetch new data ({err.message}); using what's already saved."
        return text + (f"\n    {err.hint}" if err.hint else "")
    except Exception as err:  # network hiccups shouldn't block the brief
        return f"Couldn't fetch new data ({type(err).__name__}: {err}); using what's already saved."
    finally:
        if previous is None:
            os.environ.pop(NO_SIGN_IN_ENV, None)
        else:
            os.environ[NO_SIGN_IN_ENV] = previous

    from trailtraining import config

    folder = config.current().paths.processing_directory
    source = activity_source.resolve(folder)
    if not activity_source.load_activities(source, folder):
        return f"No activities arrived. {activity_source.GET_ALL_ACTIVITIES}"
    return None


def _advice(
    status: str,
    risk_level: str,
    today_day: Optional[dict[str, Any]],
    flags: list[dict[str, Any]],
) -> str:
    codes = {f.get("code") for f in flags}
    if "injury" in codes:
        return "You logged a niggle or injury: rest or keep it very easy, and get it checked if it persists."
    hard_today = bool(today_day and today_day.get("is_hard_day"))
    tired = status == "fatigued" or risk_level == "high"
    if today_day is None:
        if tired:
            return "Recovery looks compromised: rest or a short easy session today."
        if status == "primed":
            return "You look fresh: a good day for quality if your week allows it."
        return "No plan for today: easy aerobic training fits."
    if today_day.get("is_rest_day"):
        return "Rest day: let the training soak in."
    if tired and hard_today:
        return (
            "You look tired: consider swapping today's hard session for 30-45 min easy (or rest) "
            "and moving it 1-2 days later."
        )
    if tired:
        return "You look a bit tired: keep today's session genuinely easy, or shorten it."
    if "load_spike" in codes and hard_today:
        return "Load jumped this week: do the session but keep the hard parts controlled."
    return "Go as planned."


def _plan_day(plan: Optional[dict[str, Any]], d: date) -> Optional[dict[str, Any]]:
    for day in ((plan or {}).get("plan") or {}).get("days") or []:
        if isinstance(day, dict) and str(day.get("date"))[:10] == d.isoformat():
            return day
    return None


def build_today_brief(
    prompting_dir: Path, *, today: Optional[date] = None
) -> tuple[str, dict[str, Any]]:
    from trailtraining.analysis.adherence import compare_day, load_latest_plan
    from trailtraining.analysis.status import build_status_report
    from trailtraining.forecast.forecast import run_forecasts
    from trailtraining.nutrition.targets import build_nutrition_targets, fueling_one_liner

    combined = load_combined(prompting_dir)
    today = today or date.today()
    plan = load_latest_plan(prompting_dir)
    forecast = run_forecasts(input_dir=str(prompting_dir), output_path=None)["result"]["result"]
    report = build_status_report(combined, today=today, plan=plan, goal=_goal())
    targets = build_nutrition_targets(plan, combined, goal=_goal(), today=today)
    fuel_by_date = {d["date"]: d for d in targets.get("days") or []}

    readiness = forecast.get("readiness") or {}
    risk = forecast.get("overreach_risk") or {}
    today_day = _plan_day(plan, today)
    tomorrow_day = _plan_day(plan, today + timedelta(days=1))

    lines = [f"{today.strftime('%A %d %B %Y')} · data through {report['as_of']}", ""]
    lines.append(
        f"Readiness {readiness.get('score', 0):.0f}/100 ({readiness.get('status', '?')}) · "
        f"overreach risk {risk.get('score', 0):.0f}/100 ({risk.get('level', '?')})"
    )
    race = report.get("race")
    if race:
        lines.append(
            f"Goal: {race.get('name') or 'event'} in {race['days_to_race']} days ({race['phase']} phase)"
        )
    if today_day:
        sport = str(today_day.get("sport") or "")
        sport = f"{sport} " if sport and sport != "rest" else ""
        kind = (
            "Rest day"
            if today_day.get("is_rest_day")
            else (f"{sport}{today_day.get('session_type')} {today_day.get('duration_minutes')} min")
        )
        lines.append(f"Today: {kind} - {today_day.get('title', '')}".rstrip(" -"))
        workout = str(today_day.get("workout") or "").strip()
        if workout and not today_day.get("is_rest_day"):
            lines.append(f"  {workout}")
    else:
        lines.append("Today: no planned session")
    lines.append(
        "  -> "
        + _advice(
            str(readiness.get("status", "")),
            str(risk.get("level", "")),
            today_day,
            report.get("flags") or [],
        )
    )
    if today.isoformat() in fuel_by_date:
        lines.append(f"Fuel: {fueling_one_liner(fuel_by_date[today.isoformat()])}")
        for note in fuel_by_date[today.isoformat()].get("notes") or []:
            lines.append(f"  {note}")
    if tomorrow_day:
        kind = (
            "rest"
            if tomorrow_day.get("is_rest_day")
            else (f"{tomorrow_day.get('session_type')} {tomorrow_day.get('duration_minutes')} min")
        )
        lines.append(f"Tomorrow: {kind}")
    yesterday_plan = _plan_day(plan, today - timedelta(days=1))
    if yesterday_plan and not yesterday_plan.get("is_rest_day"):
        acts = [
            a
            for day in combined
            if str(day.get("date"))[:10] == (today - timedelta(days=1)).isoformat()
            for a in (day.get("activities") or [])
            if isinstance(a, dict)
        ]
        row = compare_day(yesterday_plan, acts)
        lines.append(
            f"Yesterday: {row['planned_session']} {row['planned_minutes']} min planned -> "
            f"{row['status']} ({row['actual_minutes']} min)"
        )
    for fl in [f for f in report.get("flags") or [] if f.get("level") == "warn"][:3]:
        lines.append(f"⚠️  {fl['message']}")
    if not plan:
        lines.append(f"Tip: create a plan with `{_profile_cmd()} coach --prompt training-plan`.")

    summary = {
        "date": today.isoformat(),
        "readiness": readiness,
        "overreach_risk": risk,
        "today": today_day,
        "tomorrow": tomorrow_day,
        "fuel": fuel_by_date.get(today.isoformat()),
        "flags": report.get("flags"),
        "goal_event": (
            {k: race.get(k) for k in ("name", "race_date", "days_to_race", "phase")}
            if race
            else None
        ),
    }
    return "\n".join(lines), summary


def _notify(title: str, message: str) -> None:
    """Best-effort desktop notification (macOS / Linux)."""
    import shutil
    import subprocess

    try:
        if sys.platform == "darwin" and shutil.which("osascript"):
            # AppleScript doesn't know \\uXXXX escapes, so keep characters like "·" as they are.
            quoted = [json.dumps(t, ensure_ascii=False) for t in (message, title)]
            script = f"display notification {quoted[0]} with title {quoted[1]}"
            subprocess.run(
                ["osascript", "-e", script], check=False, timeout=10, capture_output=True
            )
        elif shutil.which("notify-send"):
            subprocess.run(["notify-send", title, message], check=False, timeout=10)
    except Exception:  # pragma: no cover - platform dependent
        pass


def cmd_today(args: argparse.Namespace) -> None:
    if getattr(args, "all", False):
        from trailtraining.commands.tools_commands import run_for_all_profiles

        flags = [
            f"--{name.replace('_', '-')}"
            for name in ("no_fetch", "quiet", "notify", "verbose")
            if getattr(args, name, False)
        ]
        _run(lambda: run_for_all_profiles(["today", *flags]))
        return
    from trailtraining.util.state import save_json

    def _inner() -> None:
        warning = None
        if not getattr(args, "no_fetch", False):
            if not getattr(args, "quiet", False):
                print("Updating your data...", flush=True)
            warning = _fetch_latest(bool(getattr(args, "verbose", False)))
        prompting_dir = _prompting_dir()
        text, summary = build_today_brief(prompting_dir)
        if warning:
            text = f"⚠️  {warning}\n" + text
        from trailtraining.home import publish_report

        publish_report("today.txt", text=text + "\n")
        save_json(prompting_dir / "today.json", summary, compact=False)
        if not getattr(args, "quiet", False):
            print(text)
        if getattr(args, "notify", False):
            lines = [ln for ln in text.splitlines() if ln.strip()]
            _notify("TrailTraining", " | ".join(lines[1:4])[:240])

    _run(_inner)
