"""Label each activity: what kind of session was it?

Stored on each activity by ``combine`` as ``session_label``, ``intensity_zone``
and ``tags``, so status reports, session reviews and the AI coach all use the
same vocabulary.

Intensity zones use the share of heart-rate reserve (``intensity_hrr``, set by
the effort model) or, when a heart-rate histogram from Strava streams is
available, the time spent at each intensity.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Optional

from trailtraining.sports import family_of

FOOT_SPORTS = {"Run", "TrailRun", "VirtualRun", "Hike", "Walk", "Snowshoe"}
RUN_SPORTS = {"Run", "TrailRun", "VirtualRun"}
STRENGTH_SPORTS = {"WeightTraining", "Crossfit", "Workout", "HighIntensityIntervalTraining"}
MOBILITY_SPORTS = {"Yoga", "Pilates"}

# Share of heart-rate reserve.
ZONE_EDGES = (("recovery", 0.55), ("easy", 0.72), ("moderate", 0.82))  # else "hard"
HARD_LABELS = {"tempo", "intervals", "hard", "race", "workout"}

LONG_MINUTES = {"foot": 90.0, "ride": 180.0, "swim": 60.0, "other": 120.0}
# Activities outside the goal's sports are tagged "cross". Without a goal: running/hiking.
DEFAULT_GOAL_FAMILIES = ("run", "hike")
# Strava workout_type: runs 1 race / 2 long / 3 workout; rides 11 race / 12 workout.
_RACE_WORKOUT = {1, 11}
_WORKOUT_WORKOUT = {3, 12}
VERT_M_PER_HOUR = 400.0
VERT_TOTAL_M = 800.0


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _sport(activity: dict[str, Any]) -> str:
    for key in ("sport_type", "type"):
        v = activity.get(key)
        if isinstance(v, str) and v:
            return v
    return "Unknown"


def intensity_zone(x: Optional[float]) -> Optional[str]:
    if x is None:
        return None
    for name, upper in ZONE_EDGES:
        if x < upper:
            return name
    return "hard"


def _hard_time_share(activity: dict[str, Any]) -> Optional[float]:
    """Share of moving time above 82% of HR reserve, from the stream histogram."""
    zones = activity.get("hr_zone_seconds")
    if not isinstance(zones, dict):
        return None
    total = sum(v for v in zones.values() if isinstance(v, (int, float)))
    if total <= 0:
        return None
    hard = float(zones.get("hard") or 0)
    return hard / total


def label_activity(
    activity: dict[str, Any], goal_families: Optional[Iterable[str]] = None
) -> dict[str, Any]:
    sport = _sport(activity)
    sport_family = family_of(sport)
    goal_fams = set(goal_families or DEFAULT_GOAL_FAMILIES)
    minutes = (_num(activity.get("moving_time")) or 0.0) / 60.0
    gain = _num(activity.get("total_elevation_gain")) or 0.0
    x = _num(activity.get("intensity_hrr"))
    zone = intensity_zone(x)
    workout_type = activity.get("workout_type")
    tags: list[str] = []

    family = (
        "foot"
        if sport in FOOT_SPORTS
        else "ride"
        if sport_family == "ride"
        else "swim"
        if sport_family == "swim"
        else "other"
    )
    if (
        family == "foot"
        and minutes > 0
        and (gain >= VERT_TOTAL_M or gain / (minutes / 60.0) >= VERT_M_PER_HOUR)
    ) or (family == "ride" and gain >= 1500 and gain / max(minutes / 60.0, 0.1) >= 600):
        tags.append("vert")

    if sport in STRENGTH_SPORTS:
        label = "strength"
    elif sport in MOBILITY_SPORTS:
        label = "mobility"
    elif workout_type in _RACE_WORKOUT and family in {"foot", "ride"}:
        label = "race"
        tags.append("race")
    else:
        hard_share = _hard_time_share(activity)
        if hard_share is not None and hard_share >= 0.15 and zone != "hard":
            label = "intervals"
        elif zone == "hard":
            label = "tempo" if minutes >= 20 else "intervals"
        elif workout_type in _WORKOUT_WORKOUT and family in {"foot", "ride"}:
            label = "workout"
        elif minutes >= LONG_MINUTES[family] or (sport in RUN_SPORTS and workout_type == 2):
            label = "long"
        elif zone == "moderate":
            label = "steady"
        elif zone == "recovery":
            label = "recovery"
        elif zone == "easy":
            label = "easy"
        else:
            label = "aerobic"  # no heart rate: intensity unknown

        if sport_family not in goal_fams and label in {
            "easy",
            "aerobic",
            "recovery",
            "steady",
            "long",
        }:
            tags.append("cross")

    return {
        "session_label": label,
        "intensity_zone": zone,
        "tags": tags,
        "sport_family": sport_family,
    }


def is_hard_session(activity: dict[str, Any]) -> bool:
    label = activity.get("session_label")
    tags = activity.get("tags") or []
    minutes = (_num(activity.get("moving_time")) or 0.0) / 60.0
    family = activity.get("sport_family") or family_of(_sport(activity))
    # A long session counts as hard once it's long for its sport (3 h rides are routine).
    long_hard = {"ride": 240.0, "swim": 90.0, "ski": 180.0}.get(str(family), 120.0)
    return label in HARD_LABELS or (label == "long" and minutes >= long_hard) or "vert" in tags


def annotate_labels(
    combined: list[dict[str, Any]], goal_families: Optional[Iterable[str]] = None
) -> dict[str, int]:
    """Label every activity. ``goal_families`` decides what counts as cross-training."""
    fams = tuple(goal_families or ())
    counts: dict[str, int] = {}
    for day in combined:
        for activity in day.get("activities") or []:
            if not isinstance(activity, dict):
                continue
            fields = label_activity(activity, fams or None)
            activity.update(fields)
            counts[fields["session_label"]] = counts.get(fields["session_label"], 0) + 1
    return counts
