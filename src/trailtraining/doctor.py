# src/trailtraining/doctor.py
"""`trailtraining doctor`: check the whole setup and say what to do next.

Every check runs (a problem in one section doesn't hide the others), blocking
problems are marked ❌, and the summary ends with the single most useful next
command.
"""

from __future__ import annotations

import errno
import os
import shutil
import socket
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

from trailtraining import config
from trailtraining.util.errors import TrailTrainingError


@dataclass
class _Report:
    issues: int = 0
    warnings: int = 0
    next_steps: list[str] = field(default_factory=list)

    def ok(self, label: str, msg: str = "") -> None:
        print(f"  ✅ {label}" + (f" - {msg}" if msg else ""))

    def warn(self, label: str, msg: str = "") -> None:
        self.warnings += 1
        print(f"  ⚠️  {label}" + (f" - {msg}" if msg else ""))

    def bad(self, label: str, msg: str = "") -> None:
        self.issues += 1
        print(f"  ❌ {label}" + (f" - {msg}" if msg else ""))

    def suggest(self, command: str) -> None:
        if command not in self.next_steps:
            self.next_steps.append(command)


def _section(title: str) -> None:
    print(f"\n{title}")


def _port_in_use(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as err:
            return err.errno == errno.EADDRINUSE
    return False


def _check_profile(r: _Report, profile: str, cmd: str) -> None:
    from trailtraining import home

    _section("Profile")
    env_path = home.settings_file(profile)
    if env_path.exists():
        r.ok("Settings", str(env_path))
    else:
        r.warn("Settings file not found", f"{env_path} (settings come only from your shell)")
        r.suggest(f"{cmd} init")
    if home.shared_settings_file().exists():
        r.ok("Shared settings", str(home.shared_settings_file()))
    r.ok("Reports", str(home.reports_dir(profile)))
    r.ok("Data folder", config.base_dir())
    if not home.uses_new_layout(profile):
        r.warn(
            "Old folder layout",
            f"run `trailtraining migrate --dry-run` to see how it would move into {home.home_root()}",
        )
        r.suggest("trailtraining migrate --dry-run")
    others = [p.name for p in home.list_profiles() if p.name != profile]
    if others:
        r.ok("Other profiles", ", ".join(others))


def _check_activities(r: _Report, cmd: str) -> bool:
    """Returns whether Strava is needed."""
    from trailtraining import activity_source

    _section("Activities")
    folder = Path(config.processing_directory())
    try:
        source = activity_source.resolve(folder)
    except TrailTrainingError as err:
        r.bad(err.message, err.hint or "")
        return False
    text = activity_source.describe(source, folder).removeprefix("Activities: ")
    if source.name == "intervals" and activity_source.load_intervals(folder)[0]:
        r.ok("Source", text)
    elif not config.intervals_api_key() and source.chosen_by == "auto":
        r.warn("Source", f"{text}. Intervals.icu is easier: it only needs an API key")
    else:
        r.warn("Source", text)
    return source.name == "strava"


def _check_strava(r: _Report, cmd: str, *, needed: bool) -> None:
    from trailtraining.data.strava import DEFAULT_REDIRECT_URI, default_token_path
    from trailtraining.pipelines.strava import _redirect_listen_address

    _section("Strava (optional)")
    raw_id = (os.getenv("STRAVA_CLIENT_ID") or "").strip()
    if not needed:
        if raw_id:
            r.ok("Set up, but not needed", "your activities come from Intervals.icu")
        else:
            r.ok("Not connected, and not needed")
        return
    if not raw_id:
        r.bad("STRAVA_CLIENT_ID missing", "copy it from https://www.strava.com/settings/api")
    elif not raw_id.isdigit():
        r.bad("STRAVA_CLIENT_ID is not a number", f"got {raw_id!r}")
    else:
        r.ok("STRAVA_CLIENT_ID set")

    if config.strava_secret():
        r.ok("STRAVA_CLIENT_SECRET set")
    else:
        r.bad("STRAVA_CLIENT_SECRET missing", "copy it from https://www.strava.com/settings/api")

    redirect = (os.getenv("STRAVA_REDIRECT_URI") or "").strip() or DEFAULT_REDIRECT_URI
    try:
        host, port, _path = _redirect_listen_address(redirect)
    except TrailTrainingError as err:
        r.bad("STRAVA_REDIRECT_URI invalid", err.hint or err.message)
        host, port = "", 0
    else:
        r.ok("Strava redirect URI", redirect)

    token_path = default_token_path()
    if token_path.exists():
        r.ok("Strava token", str(token_path))
    else:
        r.warn("Not signed in to Strava yet")
        if port and _port_in_use(host, port):
            r.warn(
                f"Port {port} is in use",
                "`connect` picks a free one unless STRAVA_REDIRECT_URI is set; if it is, use e.g. "
                "http://127.0.0.1:8765/authorization (on macOS, AirPlay Receiver uses 5000)",
            )
        r.suggest(f"{cmd} connect")


def _check_wellness(r: _Report, cmd: str) -> Optional[str]:
    from trailtraining.providers import resolve_wellness_provider

    _section("Wellness data (sleep, resting HR, HRV)")
    try:
        resolution = resolve_wellness_provider()
    except TrailTrainingError as err:
        r.bad(err.message, err.hint or "")
        return None

    provider = resolution.provider
    r.ok("Provider", f"{provider} ({resolution.source})")

    if provider == "intervals":
        if config.intervals_api_key():
            r.ok("INTERVALS_API_KEY set")
        else:
            r.bad("INTERVALS_API_KEY missing", "intervals.icu > Settings > Developer Settings")
        athlete_id = config.intervals_athlete_id()
        r.ok("INTERVALS_ATHLETE_ID", athlete_id or "0 (the key's own athlete)")
    else:
        for name, value in (
            ("GARMIN_EMAIL", config.garmin_email()),
            ("GARMIN_PASSWORD", config.garmin_password()),
        ):
            if value:
                r.ok(f"{name} set")
            else:
                r.bad(f"{name} missing")
        script = (
            os.environ.get("GARMINGDB_CLI")
            or shutil.which("garmindb_cli")
            or shutil.which("garmindb_cli.py")
        )
        if script:
            r.ok("GarminDb CLI found", script)
        else:
            r.bad(
                "GarminDb CLI missing",
                "pip install garmindb, or set GARMINGDB_CLI=/path/to/garmindb_cli.py",
            )
    return provider


def _check_ai(r: _Report) -> bool:
    from trailtraining.llm.coach import CoachConfig
    from trailtraining.llm.soft_eval import SoftEvalConfig

    _section("AI coaching (optional)")
    has_key = bool(
        (
            os.getenv("OPENROUTER_API_KEY") or os.getenv("TRAILTRAINING_OPENROUTER_API_KEY") or ""
        ).strip()
    )
    if has_key:
        r.ok("OpenRouter API key set")
    else:
        r.warn("OpenRouter API key not set", "needed only for coach, eval --soft-eval, revise-plan")

    coach_cfg = CoachConfig.from_env()
    r.ok("Plan model", coach_cfg.model)
    r.ok("Evaluation model", SoftEvalConfig.from_env().model)
    r.ok("Plan length", f"{coach_cfg.plan_days} days")
    _check_goals(r)
    return has_key


def _check_goals(r: _Report) -> None:
    from trailtraining import sports
    from trailtraining.goal import active_goals

    profile = os.getenv("TRAILTRAINING_PROFILE", "default")
    cmd = "trailtraining" if profile == "default" else f"trailtraining --profile {profile}"
    goals = active_goals()
    main = goals.main()
    if not goals:
        r.warn("No goal set", f'plans use a generic goal; set one with `{cmd} goal set "..."`')
        return
    if main is None:
        r.warn(
            "All goals are in the past",
            f'set a new one with `{cmd} goal set "..."`',
        )
        return
    where = "goals.json" if goals.source == "file" else "TRAILTRAINING_PRIMARY_GOAL"
    r.ok("Goal", f"{main.summary()} [{where}]")
    r.ok("Coach profile", sports.get_profile(main.profile).name)
    others = len(goals.upcoming()) - 1
    if others > 0:
        r.ok("Other goals", f"{others} more (see `{cmd} goal show`)")
    if goals.source == "settings":
        r.warn(
            "Goal read from free text",
            f'`{cmd} goal set "..."` lets the AI structure it (sports, date, legs, time budget)',
        )


def _check_effort_model(r: _Report, prompting: Path, fetch_cmd: str) -> None:
    from trailtraining.util.state import load_json

    try:
        rollups = load_json(prompting / "combined_rollups.json", default=None)
    except TrailTrainingError:
        rollups = None
    model = rollups.get("effort_model") if isinstance(rollups, dict) else None
    if not isinstance(model, dict):
        r.warn("Effort scoring uses the old model", f"rerun `{fetch_cmd}` to update it")
        r.suggest(fetch_cmd)
        return

    hr = model.get("heart_rate_profile") or {}
    counts = model.get("activities_scored") or {}
    by_hr = counts.get("heart_rate", 0) + counts.get("heart_rate_stream", 0)
    by_sport = counts.get("sport_default", 0)
    if not hr.get("usable"):
        r.warn(
            "Effort scoring has no heart-rate profile",
            "set TRAILTRAINING_MAX_HR and TRAILTRAINING_RESTING_HR in your profile "
            f"({by_sport} activities use sport defaults)",
        )
        return

    detail = (
        f"max {round(hr['max_hr'])} bpm ({hr.get('max_hr_source')}), "
        f"resting {round(hr['resting_hr'])} bpm ({hr.get('resting_hr_source')}); "
        f"{by_hr} activities by heart rate, {by_sport} by sport"
    )
    estimated_max = str(hr.get("max_hr_source", "")).startswith("estimated")
    if estimated_max and int(hr.get("max_hr_sample_size") or 0) < 20:
        r.warn(
            "Heart-rate profile is a rough estimate",
            detail + ". Set TRAILTRAINING_MAX_HR if you know your max heart rate",
        )
    else:
        r.ok("Effort scoring", detail)


def _check_data(
    r: _Report, cmd: str, provider: Optional[str], has_key: bool, *, today: date
) -> None:
    from trailtraining.llm.plan_dates import STALE_DATA_DAYS, last_data_date
    from trailtraining.util.state import load_json

    _section("Your data")
    prompting = Path(config.prompting_directory())
    fetch_cmd = f"{cmd} run-all-intervals" if provider == "intervals" else f"{cmd} run-all"

    summary = prompting / "combined_summary.json"
    combined = None
    if summary.exists():
        try:
            combined = load_json(summary, default=None)
        except TrailTrainingError as err:
            r.bad(err.message, f"rerun `{fetch_cmd}`")
    if not isinstance(combined, list) or not combined:
        if summary.exists() and combined is not None:
            r.warn("combined_summary.json is empty")
        else:
            r.warn("No training data downloaded yet")
        r.suggest(fetch_cmd)
        return

    latest = last_data_date(combined)
    age = (today - latest).days if latest else None
    if latest is None:
        r.warn("Could not read dates in combined_summary.json")
        r.suggest(fetch_cmd)
    elif age is not None and age >= STALE_DATA_DAYS:
        r.warn("Training data is out of date", f"latest day {latest} ({age} days ago)")
        r.suggest(fetch_cmd)
    else:
        r.ok("Training data", f"{len(combined)} days, latest {latest}")
    if latest is not None:
        from trailtraining.analysis.status import recovery_gap_message

        if gap := recovery_gap_message(combined, latest):
            r.warn("Sleep / recovery data stopped", gap)

    _check_effort_model(r, prompting, fetch_cmd)

    if (prompting / "readiness_and_risk_forecast.json").exists():
        r.ok("Forecast", "readiness_and_risk_forecast.json")
    else:
        r.suggest(f"{cmd} forecast")

    plans = [
        prompting / name
        for name in ("selected-plan.json", "revised-plan.json", "coach_brief_training-plan.json")
    ]
    existing = [p for p in plans if p.exists()]
    if existing:
        newest = max(existing, key=lambda p: p.stat().st_mtime)
        r.ok("Latest plan", newest.name)
    elif has_key:
        r.suggest(f"{cmd} coach --prompt training-plan")


def main() -> None:
    profile = os.getenv("TRAILTRAINING_PROFILE", "default")
    cmd = "trailtraining" if profile == "default" else f"trailtraining --profile {profile}"
    r = _Report()

    print(f"TrailTraining doctor (profile: {profile})")
    config.ensure_directories()

    _check_profile(r, profile, cmd)
    _check_strava(r, cmd, needed=_check_activities(r, cmd))
    provider = _check_wellness(r, cmd)
    has_key = _check_ai(r)
    _check_data(r, cmd, provider, has_key, today=date.today())

    _section("Summary")
    if r.issues:
        r.bad("Setup incomplete", f"{r.issues} problem(s) marked ❌ above must be fixed first")
        r.issues -= 1  # the summary line itself is not a separate problem
    elif r.warnings:
        r.ok("Ready", f"{r.warnings} warning(s) above")
    else:
        r.ok("Everything looks good")

    steps = r.next_steps
    if r.issues:
        # Only setup steps help while something is broken.
        steps = [s for s in steps if s.endswith(" init")]
    if steps:
        print("\nNext step:")
        print(f"  {steps[0]}")
        for extra in steps[1:3]:
            print(f"  then: {extra}")

    raise SystemExit(1 if r.issues else 0)


if __name__ == "__main__":
    main()
