"""`trailtraining init`: create ~/TrailTraining/<profile>/settings.env.

Interactive by default (secrets are typed without echo). With --template, or
when stdin is not a terminal, writes a commented template to fill in by hand.
"""

from __future__ import annotations

import getpass
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Optional

from trailtraining.llm.defaults import DEFAULT_GENERATION_MODEL, DEFAULT_SOFT_EVAL_MODEL
from trailtraining.util.errors import ConfigError

InputFn = Callable[[str], str]

PLAN_DAY_CHOICES = ("7", "14", "21", "28")


def profile_path(profile: str) -> Path:
    from trailtraining.home import settings_file

    return settings_file(profile)


def quote_env_value(value: str) -> str:
    """Quote a value so trailtraining's .env loader reads it back unchanged."""
    if '"' not in value and "\\" not in value:
        return f'"{value}"'
    if "'" not in value:
        return f"'{value}'"
    return '"' + value.replace('"', '\\"') + '"'


TEMPLATE = f"""# TrailTraining profile. Lines starting with # are comments.
# Fill in the values, then run: trailtraining --profile {{profile}} doctor

# --- Strava (required) -------------------------------------------------------
# Easiest: leave this empty and run `trailtraining --profile {{profile}} connect`.
# By hand: create an API app at https://www.strava.com/settings/api
# (set "Authorization Callback Domain" to 127.0.0.1).
STRAVA_CLIENT_ID=""
STRAVA_CLIENT_SECRET=""
# Optional; change the port if 5000 is busy (macOS AirPlay Receiver uses it).
# STRAVA_REDIRECT_URI="http://127.0.0.1:5000/authorization"

# --- Wellness data: Intervals.icu (recommended) --------------------------------
# intervals.icu > Settings > Developer Settings
INTERVALS_API_KEY=""
INTERVALS_ATHLETE_ID="0"

# --- ...or Garmin via GarminDb (pip install "trailtraining[garmin]") ----------
# GARMIN_EMAIL=""
# GARMIN_PASSWORD=""
# TRAILTRAINING_WELLNESS_PROVIDER="garmin"

# --- AI coaching (optional) ---------------------------------------------------
# https://openrouter.ai/keys
OPENROUTER_API_KEY=""
# TRAILTRAINING_LLM_MODEL="{DEFAULT_GENERATION_MODEL}"
# TRAILTRAINING_SOFT_EVAL_MODEL="{DEFAULT_SOFT_EVAL_MODEL}"

# --- Heart rate (optional) ----------------------------------------------------
# Used to score how hard each activity was. Leave unset to estimate them from
# your activities (max) and wellness data (resting).
# TRAILTRAINING_MAX_HR="188"
# TRAILTRAINING_RESTING_HR="48"

# --- Nutrition (optional) -----------------------------------------------------
# Weight is used for fueling targets in grams (otherwise taken from Intervals.icu).
# TRAILTRAINING_WEIGHT_KG="70"
# TRAILTRAINING_DIET_NOTES="vegetarian, no nuts, 20 min cooking on weekdays"
# TRAILTRAINING_RACE_HOURS="6.5"

# --- Coaching preferences -----------------------------------------------------
TRAILTRAINING_PRIMARY_GOAL=""
TRAILTRAINING_LIFESTYLE_NOTES=""
TRAILTRAINING_PLAN_DAYS="7"   # 7, 14, 21 or 28
"""


def render_profile(values: dict[str, str]) -> str:
    lines = ["# TrailTraining profile, created by `trailtraining init`.", ""]
    groups = [
        ("Strava", ["STRAVA_CLIENT_ID", "STRAVA_CLIENT_SECRET", "STRAVA_REDIRECT_URI"]),
        (
            "Wellness data",
            [
                "TRAILTRAINING_WELLNESS_PROVIDER",
                "INTERVALS_API_KEY",
                "INTERVALS_ATHLETE_ID",
                "GARMIN_EMAIL",
                "GARMIN_PASSWORD",
            ],
        ),
        ("AI coaching", ["OPENROUTER_API_KEY"]),
        ("Heart rate", ["TRAILTRAINING_MAX_HR", "TRAILTRAINING_RESTING_HR"]),
        ("Nutrition", ["TRAILTRAINING_WEIGHT_KG", "TRAILTRAINING_DIET_NOTES"]),
        (
            "Coaching preferences",
            [
                "TRAILTRAINING_PRIMARY_GOAL",
                "TRAILTRAINING_LIFESTYLE_NOTES",
                "TRAILTRAINING_PLAN_DAYS",
            ],
        ),
    ]
    for title, keys in groups:
        present = [k for k in keys if values.get(k)]
        if not present:
            continue
        lines.append(f"# --- {title}")
        lines.extend(f"{k}={quote_env_value(values[k])}" for k in present)
        lines.append("")
    return "\n".join(lines)


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():  # `init --force`: keep the old keys recoverable
        backup = path.with_name(path.name + ".bak")
        path.replace(backup)
        os.chmod(backup, 0o600)
        print(f"Your previous settings are in {backup}")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, 0o600)


def _ask(
    input_fn: InputFn,
    prompt: str,
    *,
    default: str = "",
    required: bool = False,
    validate: Optional[Callable[[str], Optional[str]]] = None,
) -> str:
    suffix = f" [{default}]" if default else ""
    while True:
        value = input_fn(f"{prompt}{suffix}: ").strip() or default
        if not value and required:
            print("  This one is required.")
            continue
        if value and validate is not None:
            problem = validate(value)
            if problem:
                print(f"  {problem}")
                continue
        return value


def _digits(value: str) -> Optional[str]:
    return None if value.isdigit() else "Expected a number (the Client ID on Strava's API page)."


def _bpm_range(lo: int, hi: int) -> Callable[[str], Optional[str]]:
    def check(value: str) -> Optional[str]:
        if value.isdigit() and lo <= int(value) <= hi:
            return None
        return f"Expected a number between {lo} and {hi}, or press Enter to skip."

    return check


def _weight(value: str) -> Optional[str]:
    try:
        kg = float(value)
    except ValueError:
        return "Expected a number in kg, e.g. 70 or 68.5, or press Enter to skip."
    return None if 25 <= kg <= 250 else "Expected a weight between 25 and 250 kg."


def _choice(options: tuple[str, ...]) -> Callable[[str], Optional[str]]:
    def check(value: str) -> Optional[str]:
        return None if value in options else f"Choose one of: {', '.join(options)}."

    return check


def collect_values(
    input_fn: InputFn, secret_fn: InputFn, shared: Optional[dict[str, str]] = None
) -> dict[str, str]:
    """Ask for each setting; skip the ones already in the shared settings file."""
    values: dict[str, str] = {}
    shared = shared or {}

    if shared.get("STRAVA_CLIENT_ID") and shared.get("STRAVA_CLIENT_SECRET"):
        print("\nStrava API app: using the one in the shared settings.")
    else:
        print("\nStrava API app (press Enter to set this up later, step by step, with `connect`)")
        values["STRAVA_CLIENT_ID"] = _ask(input_fn, "  Client ID", validate=_digits)
        if values["STRAVA_CLIENT_ID"]:
            values["STRAVA_CLIENT_SECRET"] = _ask(
                secret_fn, "  Client Secret (hidden)", required=True
            )

    print("\nWellness data (sleep, resting HR, HRV)")
    provider = _ask(
        input_fn,
        "  Source: intervals or garmin",
        default="intervals",
        validate=_choice(("intervals", "garmin")),
    )
    values["TRAILTRAINING_WELLNESS_PROVIDER"] = provider
    if provider == "intervals":
        print("  (intervals.icu > Settings > Developer Settings)")
        values["INTERVALS_API_KEY"] = _ask(secret_fn, "  Intervals API key (hidden)", required=True)
        values["INTERVALS_ATHLETE_ID"] = _ask(input_fn, "  Intervals athlete ID", default="0")
    else:
        values["GARMIN_EMAIL"] = _ask(input_fn, "  Garmin Connect email", required=True)
        values["GARMIN_PASSWORD"] = _ask(
            secret_fn, "  Garmin Connect password (hidden)", required=True
        )

    print("\nHeart rate (optional; press Enter to estimate it from your data)")
    values["TRAILTRAINING_MAX_HR"] = _ask(
        input_fn, "  Max heart rate (bpm)", validate=_bpm_range(120, 230)
    )
    values["TRAILTRAINING_RESTING_HR"] = _ask(
        input_fn, "  Resting heart rate (bpm)", validate=_bpm_range(30, 100)
    )

    print("\nNutrition (optional; press Enter to skip)")
    values["TRAILTRAINING_WEIGHT_KG"] = _ask(
        input_fn, "  Weight in kg (for fueling targets in grams)", validate=_weight
    )
    values["TRAILTRAINING_DIET_NOTES"] = _ask(
        input_fn, "  Diet notes, e.g. 'vegetarian, no nuts, quick weekday meals'"
    )

    print("\nAI coaching (optional; press Enter to skip)")
    if shared.get("OPENROUTER_API_KEY"):
        print("  OpenRouter API key: using the one in the shared settings.")
    else:
        values["OPENROUTER_API_KEY"] = _ask(secret_fn, "  OpenRouter API key (hidden)")
    values["TRAILTRAINING_PRIMARY_GOAL"] = _ask(
        input_fn,
        "  Goal in your own words, any sport, e.g. 'Gran fondo 160 km, June 2027, 8 h/week'",
    )
    values["TRAILTRAINING_LIFESTYLE_NOTES"] = _ask(
        input_fn, "  Schedule constraints, e.g. 'Weekdays indoor only; long session Saturday'"
    )
    values["TRAILTRAINING_PLAN_DAYS"] = _ask(
        input_fn, "  Plan length in days", default="7", validate=_choice(PLAN_DAY_CHOICES)
    )
    return values


def run_init(
    profile: str,
    *,
    force: bool = False,
    template: bool = False,
    input_fn: InputFn = input,
    secret_fn: InputFn = getpass.getpass,
    interactive: Optional[bool] = None,
) -> Path:
    path = profile_path(profile)
    cmd = "trailtraining" if profile == "default" else f"trailtraining --profile {profile}"

    if path.exists() and not force:
        raise ConfigError(
            message=f"Profile already exists: {path}",
            hint=f"Edit it in a text editor, or rerun `{cmd} init --force` to start over.",
        )

    if interactive is None:
        interactive = sys.stdin.isatty()

    if template or not interactive:
        _write_private(path, TEMPLATE.replace("{profile}", profile))
        print(f"Wrote a template to {path}")
        print(f"Fill it in, then run: {cmd} doctor")
        return path

    print(f"Setting up profile '{profile}'. Values are saved to {path} (readable only by you).")
    from trailtraining import home
    from trailtraining.settings import read_profile_values

    values = collect_values(input_fn, secret_fn, read_profile_values(home.shared_settings_file()))
    _write_private(path, render_profile(values))

    print(f"\n✅ Saved {path}")
    print("Next steps:")
    print(f"  {cmd} connect   # Strava, step by step")
    print(f"  {cmd} doctor")
    fetch = (
        "run-all-intervals"
        if values.get("TRAILTRAINING_WELLNESS_PROVIDER") == "intervals"
        else "run-all"
    )
    print(f"  {cmd} {fetch}")
    if not values.get("TRAILTRAINING_PRIMARY_GOAL"):
        print(f'  {cmd} goal set "..."   # what you are training for, in your own words')
    others = [p.name for p in home.list_profiles() if p.name != profile]
    if others:
        print(
            f"\nTo make '{profile}' the default instead of passing --profile: trailtraining use {profile}"
        )
    return path
