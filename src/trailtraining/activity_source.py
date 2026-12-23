"""Where activities come from: Intervals.icu (preferred) or Strava (optional).

One source at a time, so nothing is counted twice and it's always clear whether Strava's
rules apply. In "auto", Strava is only used while Intervals.icu is missing sessions.
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, Optional

from trailtraining import config
from trailtraining.util.dates import _as_date
from trailtraining.util.errors import ConfigError
from trailtraining.util.state import load_json

log = logging.getLogger(__name__)

SourceName = Literal["intervals", "strava"]
SETTING = "TRAILTRAINING_ACTIVITY_SOURCE"
INTERVALS_FILE = "intervals_activities.json"
STRAVA_FILE = "strava_activities.json"

COMPARE_DAYS = 84
ENOUGH = 0.9  # share of recent Strava sessions Intervals.icu must also have
MIN_SESSION_SECONDS = 20 * 60  # ignore warm-ups and accidental recordings

GET_ALL_ACTIVITIES = (
    "Connect your watch under Settings > Connections on intervals.icu, "
    "and use 'Download old data' there for older sessions."
)
STRAVA_AI_WARNING = (
    "Your activities come from Strava, whose API policy doesn't allow giving them to an AI. "
    "To avoid this, get them from your watch through Intervals.icu instead. " + GET_ALL_ACTIVITIES
)


@dataclass(frozen=True)
class ActivitySource:
    name: SourceName
    reason: str
    chosen_by: Literal["setting", "auto"] = "auto"

    @property
    def label(self) -> str:
        return "Intervals.icu" if self.name == "intervals" else "Strava"


def is_strava(activity: dict[str, Any]) -> bool:
    return str(activity.get("source") or "").upper() == "STRAVA" or (
        "strava" in str(activity.get("_note") or "").lower()
    )


def load_intervals(processing_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Saved activities that came straight from a watch, and how many came via Strava."""
    raw = load_json(processing_dir / INTERVALS_FILE, default=None)
    if not isinstance(raw, dict):
        return [], 0
    rows = [a for a in raw.get("activities") or [] if isinstance(a, dict) and not is_strava(a)]
    return rows, int(raw.get("from_strava") or 0)


def load_strava(processing_dir: Path) -> list[dict[str, Any]]:
    raw = load_json(processing_dir / STRAVA_FILE, default=None)
    return [a for a in raw if isinstance(a, dict)] if isinstance(raw, list) else []


def strava_connected() -> bool:
    from trailtraining.data.strava import default_token_path

    return default_token_path().exists()


def _day(activity: dict[str, Any]) -> Optional[date]:
    return _as_date(str(activity.get("start_date_local") or activity.get("start_date") or "")[:10])


def _sessions(activities: list[dict[str, Any]]) -> list[tuple[date, float]]:
    out = []
    for a in activities:
        day, seconds = _day(a), a.get("moving_time")
        if day and isinstance(seconds, (int, float)) and seconds >= MIN_SESSION_SECONDS:
            out.append((day, float(seconds)))
    return sorted(out)


def coverage(
    intervals: list[dict[str, Any]], strava: list[dict[str, Any]], *, today: date
) -> tuple[int, int]:
    """How many recent Strava sessions Intervals.icu also has: (found, total)."""
    first = today - timedelta(days=COMPARE_DAYS)
    available: dict[date, list[float]] = defaultdict(list)
    for day, seconds in _sessions(intervals):
        available[day].append(seconds)
    wanted = [(d, s) for d, s in _sessions(strava) if d >= first]
    found = 0
    for day, seconds in wanted:
        # The two services measure moving time a little differently.
        match = next((s for s in available[day] if abs(s - seconds) <= 0.25 * seconds), None)
        if match is not None:
            available[day].remove(match)
            found += 1
    return found, len(wanted)


def _setting() -> Optional[SourceName]:
    raw = (os.getenv(SETTING) or "").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw == "intervals":
        return "intervals"
    if raw == "strava":
        return "strava"
    raise ConfigError(
        message=f"{SETTING} must be auto, intervals or strava (got {raw!r}).",
        hint=f"Run `trailtraining config unset {SETTING}` to choose automatically.",
    )


def resolve(
    processing_dir: Optional[Path] = None, *, today: Optional[date] = None
) -> ActivitySource:
    from trailtraining.providers import intervals_ready

    if chosen := _setting():
        return ActivitySource(chosen, f"set with {SETTING}", "setting")
    today = today or date.today()
    folder = processing_dir or config.current().paths.processing_directory
    intervals, _ = load_intervals(folder)
    strava = load_strava(folder)
    if not intervals:
        if strava or strava_connected():
            return ActivitySource("strava", "Intervals.icu has no activities from your watch yet")
        if intervals_ready():
            return ActivitySource("intervals", "no activities yet")
        return ActivitySource("strava", "no Intervals.icu key is set")
    if not strava:
        return ActivitySource("intervals", "straight from your watch")
    found, total = coverage(intervals, strava, today=today)
    if total and found < ENOUGH * total:
        return ActivitySource(
            "strava",
            f"Intervals.icu has only {found} of your {total} sessions from the last "
            f"{COMPARE_DAYS // 7} weeks",
        )
    return ActivitySource("intervals", "straight from your watch")


def load_activities(source: ActivitySource, processing_dir: Path) -> list[dict[str, Any]]:
    if source.name == "intervals":
        return load_intervals(processing_dir)[0]
    return load_strava(processing_dir)


def describe(source: ActivitySource, processing_dir: Path) -> str:
    """What `run-all` tells the person."""
    rows = load_activities(source, processing_dir)
    days = sorted(d for a in rows if (d := _day(a)))
    text = f"Activities: {source.label} ({source.reason})"
    if days:
        text += f", {len(rows)} from {days[0]} to {days[-1]}"
    if (
        source.name == "strava"
        and source.chosen_by == "auto"
        or source.name == "intervals"
        and not rows
    ):
        text += f". {GET_ALL_ACTIVITIES}"
    elif source.name == "intervals":
        older = [d for a in load_strava(processing_dir) if (d := _day(a)) and d < days[0]]
        if len(older) >= 10:
            text += (
                f". {len(older)} older sessions exist only on Strava and aren't used; "
                "'Download old data' on intervals.icu may fetch them from your watch account"
            )
    return text


def warn_if_ai_gets_strava(rollups: Optional[dict[str, Any]]) -> None:
    """Data combined before this setting existed came from Strava."""
    if (rollups or {}).get("activity_source", "strava") != "intervals":
        log.warning("%s", STRAVA_AI_WARNING)
