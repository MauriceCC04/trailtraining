# src/trailtraining/ics_export.py
"""Generate .ics calendar files from TrainingPlanArtifact."""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path

from trailtraining.contracts import TrainingPlanArtifact
from trailtraining.util.errors import ConfigError
from trailtraining.util.state import PLAN_HINT, atomic_write_text, load_model_artifact


def _ics_escape(text: str) -> str:
    """Escape special characters per RFC 5545."""
    text = text.replace("\\", "\\\\")
    text = text.replace(";", "\\;")
    text = text.replace(",", "\\,")
    text = text.replace("\n", "\\n")
    text = text.replace("\r", "")
    return text


def _fold_line(line: str) -> str:
    """Fold long lines at 75 octets per RFC 5545."""
    encoded = line.encode("utf-8")
    if len(encoded) <= 75:
        return line
    parts: list[str] = []
    # Fold on character boundaries; simple ASCII-safe approach
    while len(line.encode("utf-8")) > 75:
        # Find safe split point
        chunk = line[:74]
        while len(chunk.encode("utf-8")) > 74:
            chunk = chunk[:-1]
        parts.append(chunk)
        line = line[len(chunk) :]
    parts.append(line)
    return "\r\n ".join(parts)


def _prop(name: str, value: str) -> str:
    return _fold_line(f"{name}:{value}") + "\r\n"


def _session_type_to_category(session_type: str, sport: str = "") -> str:
    if sport and sport != "rest" and session_type not in {"rest", "strength", "cross"}:
        from trailtraining.sports import sport_word

        return sport_word("generic", session_type, sport).upper()
    mapping = {
        "rest": "REST",
        "easy": "EASY RUN",
        "aerobic": "AEROBIC",
        "long": "LONG RUN",
        "tempo": "TEMPO",
        "intervals": "INTERVALS",
        "hills": "HILLS",
        "skills": "TECHNIQUE",
        "strength": "STRENGTH",
        "cross": "CROSS TRAINING",
    }
    return mapping.get(session_type, session_type.upper())


def _uid_namespace(value: str | None) -> str:
    raw = (value or os.getenv("TRAILTRAINING_PROFILE") or "default").strip() or "default"
    return re.sub(r"[^A-Za-z0-9._-]", "-", raw)


def _resolve_timezone(timezone_id: str) -> tzinfo:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        return ZoneInfo(timezone_id)
    except (ZoneInfoNotFoundError, ValueError) as err:
        raise ConfigError(
            message=f"Unknown timezone: {timezone_id!r}",
            hint="Use an IANA name such as 'Europe/Rome' or 'America/New_York'.",
        ) from err


def plan_to_ics(
    artifact: TrainingPlanArtifact,
    *,
    start_hour: int = 7,
    calendar_name: str = "Training Plan",
    timezone_id: str | None = None,
    uid_namespace: str | None = None,
    fueling: dict[str, list[str]] | None = None,
) -> str:
    """Return ICS text for a TrainingPlanArtifact.

    Non-rest sessions become timed events starting at ``start_hour``.
    Rest days become all-day events.

    Timezone behavior:
    - If ``timezone_id`` is provided (e.g. ``"Europe/Rome"``), the local start
      time in that zone is converted to UTC and written with a ``Z`` suffix.
      This is unambiguous and avoids having to embed a VTIMEZONE block.
    - If ``timezone_id`` is None (default), events use floating local times
      (no TZID, no ``Z`` suffix).  RFC 5545 §3.3.5 says these are
      interpreted in the viewer's local timezone, which is the correct
      default for a training plan generated without knowing the user's tz.

    UIDs are stable per profile and date (``trailtraining-<profile>-<date>``),
    so re-importing a revised plan updates the existing events instead of
    creating duplicates. ``SEQUENCE`` increases with each export so calendar
    apps treat the newer file as the latest version.
    """
    if not 0 <= int(start_hour) <= 23:
        raise ConfigError(
            message=f"start_hour must be between 0 and 23 (got {start_hour}).",
            hint="Example: --start-hour 6",
        )
    tz = _resolve_timezone(timezone_id) if timezone_id else None
    namespace = _uid_namespace(uid_namespace)
    now_utc = datetime.now(tz=timezone.utc)
    # Minutes since epoch: a monotonically increasing integer per export.
    sequence = int(now_utc.timestamp() // 60)

    dtstamp = now_utc.strftime("%Y%m%dT%H%M%SZ")

    lines: list[str] = []

    lines.append("BEGIN:VCALENDAR\r\n")
    lines.append("VERSION:2.0\r\n")
    lines.append("PRODID:-//TrailTraining//Training Plan//EN\r\n")
    lines.append("CALSCALE:GREGORIAN\r\n")
    lines.append("METHOD:PUBLISH\r\n")
    lines.append(_prop("X-WR-CALNAME", _ics_escape(calendar_name)))

    if timezone_id:
        lines.append(_prop("X-WR-TIMEZONE", timezone_id))

    for day in artifact.plan.days:
        # Parse date — day.date is now a proper date object from contracts
        day_date = day.date
        year, month, day_num = day_date.year, day_date.month, day_date.day

        event_uid = f"trailtraining-{namespace}-{day_date.isoformat()}@trailtraining"

        # Build description block
        desc_parts = []
        if day.workout:
            desc_parts.append(day.workout)
        if day.purpose:
            desc_parts.append(f"Purpose: {day.purpose}")
        if day.target_intensity and day.target_intensity not in ("N/A", "Off", ""):
            desc_parts.append(f"Intensity: {day.target_intensity}")
        if day.terrain and day.terrain not in ("N/A", ""):
            desc_parts.append(f"Terrain: {day.terrain}")
        fuel_lines = (fueling or {}).get(day_date.isoformat())
        if fuel_lines:
            desc_parts.append("Fuel:\n" + "\n".join(f"- {line}" for line in fuel_lines))
        description = _ics_escape("\n\n".join(desc_parts))

        summary = _ics_escape(day.title)
        category = _session_type_to_category(day.session_type, day.sport)

        lines.append("BEGIN:VEVENT\r\n")
        lines.append(_prop("UID", event_uid))
        lines.append(_prop("DTSTAMP", dtstamp))
        lines.append(_prop("SEQUENCE", str(sequence)))
        lines.append(_prop("SUMMARY", summary))
        lines.append(_prop("DESCRIPTION", description))
        lines.append(_prop("CATEGORIES", category))

        if day.is_rest_day or day.duration_minutes == 0:
            # All-day event (always floating — DATE values have no tz)
            dtstart = f"{year:04d}{month:02d}{day_num:02d}"
            next_day = datetime(year, month, day_num) + timedelta(days=1)
            dtend = next_day.strftime("%Y%m%d")
            lines.append(_prop("DTSTART;VALUE=DATE", dtstart))
            lines.append(_prop("DTEND;VALUE=DATE", dtend))
        else:
            # Timed event at start_hour
            start_dt = datetime(year, month, day_num, start_hour, 0, 0)
            end_dt = start_dt + timedelta(minutes=day.duration_minutes)
            fmt = "%Y%m%dT%H%M%S"

            if tz is not None:
                start_utc = start_dt.replace(tzinfo=tz).astimezone(timezone.utc)
                end_utc = start_utc + timedelta(minutes=day.duration_minutes)
                lines.append(_prop("DTSTART", start_utc.strftime(fmt) + "Z"))
                lines.append(_prop("DTEND", end_utc.strftime(fmt) + "Z"))
            else:
                # Floating local time (no TZID, no Z suffix)
                lines.append(_prop("DTSTART", start_dt.strftime(fmt)))
                lines.append(_prop("DTEND", end_dt.strftime(fmt)))
            # RFC 5545: DTEND and DURATION must not both appear, so only DTEND is written.

        lines.append("END:VEVENT\r\n")

    lines.append("END:VCALENDAR\r\n")
    return "".join(lines)


_PLAN_CANDIDATES = (
    # Order is the tie-break preference when files share an mtime.
    "selected-plan.json",  # pairwise winner written by revise-plan
    "revised-plan.json",
    "coach_brief_training-plan.json",
)

# revise-plan writes revised-plan.json and selected-plan.json moments apart;
# treat files this close together as coming from the same run.
_SAME_RUN_SECONDS = 5.0


def find_latest_plan(prompting_dir: str) -> Path:
    """Return the training plan JSON to export from *prompting_dir*.

    Picks the most recently written plan. ``selected-plan.json`` (the plan the
    pairwise judge preferred, which may be the original) wins over
    ``revised-plan.json`` from the same revise run. A newer
    ``coach_brief_training-plan.json`` (a fresh plan) wins over both.
    """
    found = [Path(prompting_dir) / name for name in _PLAN_CANDIDATES]
    found = [p for p in found if p.exists()]
    if not found:
        from trailtraining.util.errors import MissingArtifactError

        raise MissingArtifactError(
            message=f"No training plan found in {prompting_dir}.",
            hint="Run `trailtraining coach --prompt training-plan` (and optionally "
            "`revise-plan`) first, or pass --input <prompting dir>.",
        )

    newest = max(p.stat().st_mtime for p in found)
    recent = [p for p in found if newest - p.stat().st_mtime <= _SAME_RUN_SECONDS]
    return min(recent, key=lambda p: _PLAN_CANDIDATES.index(p.name))


def _fueling_by_date(artifact: TrainingPlanArtifact, prompting_dir: Path) -> dict[str, list[str]]:
    """Fueling notes per plan day; empty if they can't be computed."""
    import logging

    from trailtraining.nutrition.targets import build_nutrition_targets, fueling_details
    from trailtraining.util.state import load_json

    try:
        combined = load_json(prompting_dir / "combined_summary.json", default=None)
        plan = artifact.model_dump(mode="json")
        first = min((d.date for d in artifact.plan.days), default=None)
        targets = build_nutrition_targets(
            plan,
            combined if isinstance(combined, list) else [],
            goal="",  # the profile's goals
            today=first,
        )
        return {d["date"]: fueling_details(d) for d in targets["days"] if d["band"] != "rest"}
    except Exception as exc:  # fueling notes are a nice-to-have
        logging.getLogger(__name__).debug("No fueling notes: %s", exc)
        return {}


def export_plan_to_ics(
    prompting_dir: str,
    *,
    output_path: str | None = None,
    start_hour: int = 7,
    calendar_name: str = "Training Plan",
    timezone_id: str | None = None,
    include_fueling: bool = True,
) -> tuple[Path, Path]:
    """Load the most recent plan, write an ICS file, return (plan_path, ics_path)."""

    plan_path = find_latest_plan(prompting_dir)
    artifact = load_model_artifact(
        plan_path, TrainingPlanArtifact, what="training plan", hint=PLAN_HINT
    )

    ics_text = plan_to_ics(
        artifact,
        start_hour=start_hour,
        calendar_name=calendar_name,
        timezone_id=timezone_id,
        fueling=_fueling_by_date(artifact, Path(prompting_dir)) if include_fueling else None,
    )

    if output_path:
        ics_path = Path(output_path).expanduser().resolve()
    else:
        ics_path = Path(prompting_dir) / "training-plan.ics"

    atomic_write_text(ics_path, ics_text)
    return plan_path, ics_path


# Allow running as a standalone script for quick testing
if __name__ == "__main__":  # pragma: no cover
    import sys

    from trailtraining import config

    _, ics_path = export_plan_to_ics(config.prompting_directory())
    print(f"[Saved] {ics_path}")
    if "--open" in sys.argv:
        import subprocess

        subprocess.run(["open", str(ics_path)], check=False)
