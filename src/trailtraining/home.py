"""Where TrailTraining keeps things: one visible folder per person.

    ~/TrailTraining/                 (TRAILTRAINING_HOME to move it, e.g. to iCloud Drive)
    ├── settings.env                 shared defaults (OpenRouter key, models, Strava app)
    ├── me/
    │   ├── settings.env             this person's settings (override the shared ones)
    │   ├── Reports/                 files you open: report, today, status, plan, calendar, meal plan
    │   └── .data/                   downloads, internal JSON, Strava token, GarminDb (private)
    └── mom/ ...

Older installs kept settings in ~/.trailtraining/profiles/<name>.env and data in
~/trailtraining-data/<name> (or a custom TRAILTRAINING_BASE_DIR). Those keep
working until `trailtraining migrate` moves them here.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from trailtraining.util.errors import ConfigError

HOME_ENV = "TRAILTRAINING_HOME"
SETTINGS_FILE = "settings.env"
REPORTS_DIR = "Reports"
DATA_DIR = ".data"
ACTIVE_FILE = ".active-profile"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def home_root() -> Path:
    raw = (os.getenv(HOME_ENV) or "").strip()
    return Path(raw).expanduser() if raw else Path.home() / "TrailTraining"


def legacy_profiles_dir() -> Path:
    return Path.home() / ".trailtraining" / "profiles"


def legacy_profile_file(profile: str) -> Path:
    return legacy_profiles_dir() / f"{profile}.env"


def legacy_data_root() -> Path:
    return Path.home() / "trailtraining-data"


def validate_name(profile: str) -> str:
    name = (profile or "").strip()
    if not _NAME_RE.match(name):
        raise ConfigError(
            message=f"Invalid profile name: {profile!r}",
            hint="Use letters, numbers, - or _, e.g. 'me' or 'mom'.",
        )
    return name


def profile_dir(profile: str) -> Path:
    return home_root() / profile


def profile_settings_file(profile: str) -> Path:
    return profile_dir(profile) / SETTINGS_FILE


def shared_settings_file() -> Path:
    return home_root() / SETTINGS_FILE


def uses_new_layout(profile: str) -> bool:
    """New layout unless only an old-style profile file exists."""
    return profile_settings_file(profile).exists() or not legacy_profile_file(profile).exists()


def settings_file(profile: str) -> Path:
    """The file `init` and `config set` write for this profile."""
    return (
        profile_settings_file(profile) if uses_new_layout(profile) else legacy_profile_file(profile)
    )


def default_data_dir(profile: str) -> Path:
    if uses_new_layout(profile):
        return profile_dir(profile) / DATA_DIR
    return legacy_data_root() / profile


def current_profile() -> str:
    return (os.getenv("TRAILTRAINING_PROFILE") or "default").strip() or "default"


def reports_dir(profile: Optional[str] = None) -> Path:
    profile = profile or current_profile()
    if uses_new_layout(profile):
        return profile_dir(profile) / REPORTS_DIR
    from trailtraining import config

    return Path(config.base_dir()) / REPORTS_DIR


def goals_file(profile: Optional[str] = None) -> Path:
    """goals.json: next to settings.env (new layout) or in the data folder (old layout)."""
    profile = profile or current_profile()
    if uses_new_layout(profile):
        return profile_dir(profile) / "goals.json"
    from trailtraining import config

    return Path(config.base_dir()) / "goals.json"


def garmin_dir(profile: Optional[str] = None) -> Path:
    """Per-profile GarminDb config and session (kept with the data in the new layout)."""
    profile = profile or current_profile()
    if uses_new_layout(profile):
        from trailtraining import config

        return Path(config.base_dir()) / "garmin"
    return Path.home() / ".trailtraining" / "garmin" / profile


@dataclass(frozen=True)
class ProfileInfo:
    name: str
    layout: str  # "new" or "old"
    settings: Path


def list_profiles() -> list[ProfileInfo]:
    found: dict[str, ProfileInfo] = {}
    root = home_root()
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if (
                child.is_dir()
                and not child.name.startswith(".")
                and (child / SETTINGS_FILE).exists()
            ):
                found[child.name] = ProfileInfo(child.name, "new", child / SETTINGS_FILE)
    legacy = legacy_profiles_dir()
    if legacy.is_dir():
        for f in sorted(legacy.glob("*.env")):
            if f.stem not in found:
                found[f.stem] = ProfileInfo(f.stem, "old", f)
    return list(found.values())


def active_profile_file() -> Path:
    return home_root() / ACTIVE_FILE


def read_active_profile() -> Optional[str]:
    path = active_profile_file()
    if not path.exists():
        return None
    name = path.read_text(encoding="utf-8").strip()
    return name if _NAME_RE.match(name) else None


def default_profile() -> str:
    """--profile default: env, then `trailtraining use`, then the only profile, then 'default'."""
    env = (os.getenv("TRAILTRAINING_PROFILE") or "").strip()
    if env:
        return env
    active = read_active_profile()
    if active:
        return active
    profiles = list_profiles()
    if len(profiles) == 1:
        return profiles[0].name
    return "default"


def set_active_profile(profile: str) -> Path:
    name = validate_name(profile)
    if name not in {p.name for p in list_profiles()}:
        raise ConfigError(
            message=f"No profile named {name!r}.",
            hint=f"Create it with `trailtraining --profile {name} init`, or see `trailtraining profiles`.",
        )
    path = active_profile_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(name + "\n", encoding="utf-8")
    return path


def publish_report(name: str, *, text: Optional[str] = None, source: Optional[Path] = None) -> Path:
    """Put a human-readable file into the profile's Reports folder."""
    out_dir = reports_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    if text is not None:
        out.write_text(text, encoding="utf-8")
    elif source is not None and Path(source).exists() and Path(source).resolve() != out.resolve():
        shutil.copyfile(source, out)
    return out


def publish_latest_plan(prompting_dir: Path) -> Optional[Path]:
    """Copy the plan you'd export (selected > revised > coach) to Reports/training-plan.txt."""
    from trailtraining.ics_export import find_latest_plan
    from trailtraining.util.errors import TrailTrainingError

    try:
        plan_json = find_latest_plan(str(prompting_dir))
    except TrailTrainingError:
        return None
    txt = plan_json.with_suffix(".txt")
    return publish_report("training-plan.txt", source=txt) if txt.exists() else None


def settings_hint(profile: Optional[str] = None) -> str:
    profile = profile or current_profile()
    return str(settings_file(profile)).replace(str(Path.home()), "~", 1)
