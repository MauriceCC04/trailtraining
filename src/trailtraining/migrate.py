"""`trailtraining migrate`: move old-style profiles into ~/TrailTraining/<name>/.

Old layout                                   New layout
~/.trailtraining/profiles/<name>.env    ->   ~/TrailTraining/<name>/settings.env
data folder (TRAILTRAINING_BASE_DIR     ->   ~/TrailTraining/<name>/.data/
  or ~/trailtraining-data/<name>)
~/.trailtraining/garmin/<name>/         ->   ~/TrailTraining/<name>/.data/garmin/
readable files in prompting/            ->   ~/TrailTraining/<name>/Reports/ (copied)

Settings that are identical in every migrated profile (OpenRouter key, models,
Strava app) move to the shared ~/TrailTraining/settings.env.

Safety: the plan is shown first; folders are moved (renamed), never deleted;
the old settings file is kept as <name>.env.migrated; anything already in the
new place is left alone; leftovers are listed for you to check, not removed.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from trailtraining import home

SHAREABLE_KEYS = (
    "OPENROUTER_API_KEY",
    "TRAILTRAINING_OPENROUTER_API_KEY",
    "TRAILTRAINING_LLM_MODEL",
    "TRAILTRAINING_SOFT_EVAL_MODEL",
    "STRAVA_CLIENT_ID",
    "STRAVA_CLIENT_SECRET",
    "STRAVA_REDIRECT_URI",
)
# Data-folder names created by older versions at the top of ~/trailtraining-data.
LEGACY_TOP_LEVEL = {
    "processing",
    "prompting",
    "RHR",
    "Sleep",
    "FitFiles",
    "DBs",
    "Plugins",
    "models",
    "tokens",
    "_garmin_db_backup",
}
REPORT_SOURCES = (
    ("report.html", "report.html"),
    ("training-plan.ics", "training-plan.ics"),
    ("coach_brief_recovery-status.md", "recovery-status.md"),
    ("coach_brief_meal-plan.md", "meal-plan.md"),
    ("coach_brief_session-review.md", "session-review.md"),
    ("coach_brief_race-fueling.md", "race-fueling.md"),
)
_BASE_DIR_LINE = re.compile(r"^\s*(export\s+)?TRAILTRAINING_BASE_DIR\s*=")


@dataclass
class ProfilePlan:
    name: str
    legacy_settings: Path
    legacy_data: Optional[Path]
    legacy_garmin: Optional[Path]
    target_dir: Path
    settings_text: str
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass
class MigrationPlan:
    profiles: list[ProfilePlan]
    shared: dict[str, str]
    leftovers: list[tuple[Path, str]]

    @property
    def actionable(self) -> list[ProfilePlan]:
        return [p for p in self.profiles if p.ok]


def _legacy_values(path: Path) -> dict[str, str]:
    from trailtraining.settings import read_profile_values

    return read_profile_values(path)


def _is_relative_to(path: Path, other: Path) -> bool:
    try:
        path.resolve().relative_to(other.resolve())
        return True
    except ValueError:
        return False


def _rewrite_settings(text: str, *, drop_keys: set[str], name: str) -> str:
    out = [f"# Settings for '{name}', moved here by `trailtraining migrate`.", ""]
    for line in text.splitlines():
        stripped = line.strip()
        if _BASE_DIR_LINE.match(stripped):
            out.append("# " + stripped + "   # data now lives in ./.data")
            continue
        key = stripped.removeprefix("export ").split("=", 1)[0].strip() if "=" in stripped else ""
        if key and not stripped.startswith("#") and key in drop_keys:
            out.append(f"# {key} now comes from the shared settings.env")
            continue
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


def build_plan(names: Optional[list[str]] = None) -> MigrationPlan:
    legacy_dir = home.legacy_profiles_dir()
    files = sorted(legacy_dir.glob("*.env")) if legacy_dir.is_dir() else []
    if names:
        files = [f for f in files if f.stem in set(names)]

    values = {f.stem: _legacy_values(f) for f in files}
    bases: dict[str, Optional[Path]] = {}
    for f in files:
        raw = values[f.stem].get("TRAILTRAINING_BASE_DIR") or ""
        base = Path(raw).expanduser() if raw else home.legacy_data_root() / f.stem
        bases[f.stem] = base if base.exists() else None

    shared: dict[str, str] = {}
    existing_shared = _legacy_values(home.shared_settings_file())
    if len(files) >= 2:
        for key in SHAREABLE_KEYS:
            found = [values[f.stem].get(key) or "" for f in files]
            if found[0] and all(v == found[0] for v in found) and key not in existing_shared:
                shared[key] = found[0]

    profiles: list[ProfilePlan] = []
    for f in files:
        name = f.stem
        target = home.profile_dir(name)
        garmin = Path.home() / ".trailtraining" / "garmin" / name
        plan = ProfilePlan(
            name=name,
            legacy_settings=f,
            legacy_data=bases[name],
            legacy_garmin=garmin if garmin.exists() else None,
            target_dir=target,
            settings_text=_rewrite_settings(
                f.read_text(encoding="utf-8"), drop_keys=set(shared), name=name
            ),
        )
        try:
            home.validate_name(name)
        except Exception:
            plan.problems.append("name has unsupported characters; rename the .env file first")
        if (target / home.SETTINGS_FILE).exists():
            plan.problems.append(f"already set up in {target}")
        data_target = target / home.DATA_DIR
        if data_target.exists() and any(data_target.iterdir()):
            plan.problems.append(f"{data_target} already has files")
        data_base = bases[name]
        if data_base is not None:
            if data_base.resolve() == home.legacy_data_root().resolve():
                plan.problems.append(
                    f"its data folder is the whole {data_base}; move the files by hand"
                )
            elif _is_relative_to(home.home_root(), data_base):
                plan.problems.append(f"its data folder {data_base} contains {home.home_root()}")
            for other, other_base in bases.items():
                if (
                    other != name
                    and other_base is not None
                    and _is_relative_to(other_base, data_base)
                ):
                    plan.problems.append(f"its data folder also contains {other}'s data")
        profiles.append(plan)

    moved = {p.legacy_data.resolve() for p in profiles if p.ok and p.legacy_data}
    leftovers: list[tuple[Path, str]] = []
    root = home.legacy_data_root()
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.resolve() in moved or child.name.startswith("."):
                continue
            if child.name in LEGACY_TOP_LEVEL:
                leftovers.append((child, "from an older version, before profiles"))
            elif child.name == "YOUR_PROFILE":
                leftovers.append((child, "created from an example placeholder"))
            elif child.is_dir() and child.name in values:
                leftovers.append((child, f"unused: {child.name}'s data lives elsewhere"))
            elif child.is_dir():
                leftovers.append((child, "not used by any profile"))
    old_gdb = Path.home() / ".GarminDb"
    if old_gdb.exists():
        leftovers.append(
            (old_gdb, "GarminDb config from before profiles (profiles keep their own)")
        )
    return MigrationPlan(profiles=profiles, shared=shared, leftovers=leftovers)


def describe(plan: MigrationPlan) -> str:
    root = home.home_root()
    lines: list[str] = []
    if not plan.profiles:
        return f"Nothing to migrate: no old-style profiles in {home.legacy_profiles_dir()}."
    lines.append(f"Plan: move {len(plan.actionable)} profile(s) into {root}\n")
    if plan.shared:
        lines.append(f"Shared settings -> {home.shared_settings_file()}")
        lines.extend(f"  {key}" for key in plan.shared)
        lines.append("")
    for p in plan.profiles:
        if not p.ok:
            lines.append(f"{p.name}: skipped ({'; '.join(p.problems)})")
            continue
        lines.append(f"{p.name}:")
        lines.append(f"  settings  {p.legacy_settings} -> {p.target_dir / home.SETTINGS_FILE}")
        if p.legacy_data:
            lines.append(f"  data      {p.legacy_data} -> {p.target_dir / home.DATA_DIR}")
        else:
            lines.append("  data      (no data folder yet; created on the next fetch)")
        if p.legacy_garmin:
            lines.append(
                f"  garmin    {p.legacy_garmin} -> {p.target_dir / home.DATA_DIR / 'garmin'}"
            )
        lines.append(f"  reports   readable files copied to {p.target_dir / home.REPORTS_DIR}")
        lines.append(f"  old settings kept as {p.legacy_settings.name}.migrated")
    if plan.leftovers:
        lines.append("\nLeft alone (check, then delete if you don't need them):")
        lines.extend(f"  {path}  - {why}" for path, why in plan.leftovers)
    return "\n".join(lines)


def apply(plan: MigrationPlan) -> list[str]:
    from trailtraining.settings import set_value

    done: list[str] = []
    root = home.home_root()
    root.mkdir(parents=True, exist_ok=True)

    if plan.shared:
        for key, value in plan.shared.items():
            set_value("_shared", key, value, allow_unknown=True, shared=True)
        done.append(f"wrote shared settings to {home.shared_settings_file()}")

    for p in plan.actionable:
        p.target_dir.mkdir(parents=True, exist_ok=True)
        data_target = p.target_dir / home.DATA_DIR
        if p.legacy_data:
            if data_target.exists() and not any(data_target.iterdir()):
                data_target.rmdir()
            shutil.move(str(p.legacy_data), str(data_target))
            done.append(f"{p.name}: moved data to {data_target}")
        else:
            data_target.mkdir(parents=True, exist_ok=True)
        if p.legacy_garmin:
            garmin_target = data_target / "garmin"
            if garmin_target.exists():
                done.append(
                    f"{p.name}: kept existing {garmin_target}; old {p.legacy_garmin} left in place"
                )
            else:
                shutil.move(str(p.legacy_garmin), str(garmin_target))
                done.append(f"{p.name}: moved Garmin settings")

        settings = p.target_dir / home.SETTINGS_FILE
        _write_private(settings, p.settings_text)
        p.legacy_settings.rename(p.legacy_settings.with_name(p.legacy_settings.name + ".migrated"))
        done.append(f"{p.name}: settings now in {settings}")

        reports = p.target_dir / home.REPORTS_DIR
        reports.mkdir(exist_ok=True)
        prompting = data_target / "prompting"
        copied = 0
        for src_name, dst_name in REPORT_SOURCES:
            src = prompting / src_name
            if src.exists() and not (reports / dst_name).exists():
                shutil.copyfile(src, reports / dst_name)
                copied += 1
        plan_txt = _latest_plan_text(prompting)
        if plan_txt is not None:
            shutil.copyfile(plan_txt, reports / "training-plan.txt")
            copied += 1
        if copied:
            done.append(f"{p.name}: copied {copied} readable file(s) to {reports}")
    return done


def _latest_plan_text(prompting: Path) -> Optional[Path]:
    from trailtraining.ics_export import find_latest_plan
    from trailtraining.util.errors import TrailTrainingError

    if not prompting.is_dir():
        return None
    try:
        txt = find_latest_plan(str(prompting)).with_suffix(".txt")
    except TrailTrainingError:
        return None
    return txt if txt.exists() else None


def _write_private(path: Path, text: str) -> None:
    import os

    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, 0o600)
