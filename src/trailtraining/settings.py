"""Known profile settings, and safe editing of the profile .env file.

Used by `trailtraining config show|set|unset|path`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from trailtraining.util.errors import ConfigError


@dataclass(frozen=True)
class Setting:
    key: str
    group: str
    description: str
    secret: bool = False
    default: str = ""


SETTINGS: tuple[Setting, ...] = (
    Setting("STRAVA_CLIENT_ID", "Strava", "Strava API app client ID"),
    Setting("STRAVA_CLIENT_SECRET", "Strava", "Strava API app client secret", secret=True),
    Setting(
        "STRAVA_REDIRECT_URI",
        "Strava",
        "Local sign-in callback",
        default="http://127.0.0.1:5000/authorization",
    ),
    Setting(
        "TRAILTRAINING_ACTIVITY_SOURCE",
        "Data",
        "intervals, strava, or auto (Intervals.icu once it has your recent sessions)",
        default="auto",
    ),
    Setting("TRAILTRAINING_WELLNESS_PROVIDER", "Wellness", "intervals or garmin", default="auto"),
    Setting("INTERVALS_API_KEY", "Wellness", "Intervals.icu API key", secret=True),
    Setting("INTERVALS_ATHLETE_ID", "Wellness", "Intervals.icu athlete ID", default="0"),
    Setting("GARMIN_EMAIL", "Wellness", "Garmin Connect email"),
    Setting("GARMIN_PASSWORD", "Wellness", "Garmin Connect password", secret=True),
    Setting("OPENROUTER_API_KEY", "AI", "OpenRouter API key", secret=True),
    Setting("TRAILTRAINING_LLM_MODEL", "AI", "Plan model"),
    Setting("TRAILTRAINING_CHAT_MODEL", "AI", "Chat model (default: the plan model)"),
    Setting("TRAILTRAINING_SOFT_EVAL_MODEL", "AI", "Evaluation model"),
    Setting(
        "TRAILTRAINING_PRIMARY_GOAL",
        "Coaching",
        "Goal in your own words (any sport); `goal set` saves a structured version",
    ),
    Setting("TRAILTRAINING_LIFESTYLE_NOTES", "Coaching", "Schedule and access constraints"),
    Setting(
        "TRAILTRAINING_TRAINING_CYCLE",
        "Coaching",
        "Hard:easy weeks, e.g. 3:1 (detected from your history if unset)",
    ),
    Setting("TRAILTRAINING_PLAN_DAYS", "Coaching", "7, 14, 21 or 28", default="7"),
    Setting("TRAILTRAINING_PLAN_START", "Coaching", "YYYY-MM-DD, today or tomorrow"),
    Setting("TRAILTRAINING_MAX_HR", "Body", "Max heart rate (bpm)"),
    Setting("TRAILTRAINING_RESTING_HR", "Body", "Resting heart rate (bpm)"),
    Setting("TRAILTRAINING_WEIGHT_KG", "Body", "Weight in kg (otherwise from Intervals.icu)"),
    Setting("TRAILTRAINING_DIET_NOTES", "Nutrition", "e.g. 'vegetarian, no nuts, 20 min cooking'"),
    Setting("TRAILTRAINING_RACE_HOURS", "Nutrition", "Expected race finish time in hours"),
    Setting(
        "TRAILTRAINING_STRAVA_STREAMS",
        "Data",
        "Fetch heart-rate streams for better effort scoring (1/0)",
        default="1",
    ),
    Setting("TRAILTRAINING_BASE_DIR", "Data", "Data folder"),
    Setting("TRAILTRAINING_LOG_LEVEL", "Data", "DEBUG, INFO, WARNING", default="INFO"),
)
BY_KEY = {s.key: s for s in SETTINGS}

_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def profile_path(profile: str) -> Path:
    from trailtraining.home import settings_file

    return settings_file(profile)


def shared_path() -> Path:
    from trailtraining.home import shared_settings_file

    return shared_settings_file()


def read_profile_values(path: Path) -> dict[str, str]:
    from trailtraining.commands.common import _parse_env_value

    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        k, v = line.split("=", 1)
        out[k.strip()] = _parse_env_value(v)
    return out


def mask(value: str) -> str:
    if len(value) <= 6:
        return "•" * len(value)
    return value[:4] + "…" + value[-2:]


def describe_settings(profile: str) -> list[dict[str, str]]:
    in_file = read_profile_values(profile_path(profile))
    in_shared = read_profile_values(shared_path())
    rows = []
    for s in SETTINGS:
        env_value = os.environ.get(s.key)
        file_value = in_file.get(s.key)
        shared_value = in_shared.get(s.key)
        if file_value is not None and file_value != "" and env_value in (None, file_value):
            value, source = file_value, "profile"
        elif shared_value not in (None, "") and env_value in (None, shared_value):
            value, source = str(shared_value), "shared"
        elif env_value not in (None, ""):
            value, source = str(env_value), "environment"
        else:
            value, source = s.default, "default" if s.default else "not set"
        shown = mask(value) if (s.secret and value) else value
        rows.append(
            {
                "group": s.group,
                "key": s.key,
                "value": shown,
                "source": source,
                "description": s.description,
            }
        )
    return rows


def _validate(key: str, value: Optional[str]) -> None:
    if not _KEY_RE.match(key):
        raise ConfigError(
            message=f"Not a valid setting name: {key!r}", hint="Use UPPER_CASE names."
        )
    if value is not None and ("\n" in value or "\r" in value):
        raise ConfigError(message="Values cannot contain line breaks.")


def set_value(
    profile: str,
    key: str,
    value: str,
    *,
    allow_unknown: bool = False,
    shared: bool = False,
) -> Path:
    from trailtraining.init_profile import quote_env_value

    key = key.strip().upper()
    _validate(key, value)
    if key not in BY_KEY and not allow_unknown:
        raise ConfigError(
            message=f"Unknown setting: {key}",
            hint="See `trailtraining config show` for the list, or add --force to set it anyway.",
        )
    path = shared_path() if shared else profile_path(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    new_line = f"{key}={quote_env_value(value)}"
    pattern = re.compile(rf"^\s*(export\s+)?{re.escape(key)}\s*=")
    replaced = False
    out: list[str] = []
    for line in lines:
        if pattern.match(line):
            if not replaced:
                out.append(new_line)
                replaced = True
            continue  # drop duplicates of the same key
        out.append(line)
    if not replaced:
        out.append(new_line)
    _write_private(path, "\n".join(out) + "\n")
    return path


def unset_value(profile: str, key: str, *, shared: bool = False) -> bool:
    key = key.strip().upper()
    _validate(key, None)
    path = shared_path() if shared else profile_path(profile)
    if not path.exists():
        return False
    pattern = re.compile(rf"^\s*(export\s+)?{re.escape(key)}\s*=")
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if not pattern.match(line)]
    if len(kept) == len(lines):
        return False
    _write_private(path, "\n".join(kept) + "\n")
    return True


def _write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, 0o600)
