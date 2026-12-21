"""Label each activity: what kind of session was it?

Stored on each activity by ``combine`` as ``session_label``, ``intensity_zone``
and ``tags``, so status reports, session reviews and the AI coach all use the
same vocabulary.

Intensity zones use the share of heart-rate reserve (``intensity_hrr``, set by
the effort model) or, when a heart-rate histogram from Strava streams is
available, the time spent at each intensity.
"""

from __future__ import annotations

from typing import Any, Optional

FOOT_SPORTS = {"Run", "TrailRun", "VirtualRun", "Hike", "Walk", "Snowshoe"}
RUN_SPORTS = {"Run", "TrailRun", "VirtualRun"}
STRENGTH_SPORTS = {"WeightTraining", "Crossfit", "Workout", "HighIntensityIntervalTraining"}
MOBILITY_SPORTS = {"Yoga", "Pilates"}

# Share of heart-rate reserve.
ZONE_EDGES = (("recovery", 0.55), ("easy", 0.72), ("moderate", 0.82))  # else "hard"
HARD_LABELS = {"tempo", "intervals", "hard", "race", "workout"}

LONG_MINUTES = {"foot": 90.0, "ride": 180.0, "other": 120.0}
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


def label_activity(activity: dict[str, Any]) -> dict[str, Any]:
    sport = _sport(activity)
    minutes = (_num(activity.get("moving_time")) or 0.0) / 60.0
    gain = _num(activity.get("total_elevation_gain")) or 0.0
    x = _num(activity.get("intensity_hrr"))
    zone = intensity_zone(x)
    workout_type = activity.get("workout_type")
    tags: list[str] = []

    family = "foot" if sport in FOOT_SPORTS else "ride" if "Ride" in sport else "other"
    if (
        family == "foot"
        and minutes > 0
        and (gain >= VERT_TOTAL_M or gain / (minutes / 60.0) >= VERT_M_PER_HOUR)
    ):
        tags.append("vert")

    if sport in STRENGTH_SPORTS:
        label = "strength"
    elif sport in MOBILITY_SPORTS:
        label = "mobility"
    elif sport in RUN_SPORTS and workout_type == 1:
        label = "race"
        tags.append("race")
    else:
        hard_share = _hard_time_share(activity)
        if hard_share is not None and hard_share >= 0.15 and zone != "hard":
            label = "intervals"
        elif zone == "hard":
            label = "tempo" if minutes >= 20 else "intervals"
        elif sport in RUN_SPORTS and workout_type == 3:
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

        if family != "foot" and label in {"easy", "aerobic", "recovery", "steady", "long"}:
            tags.append("cross")

    return {"session_label": label, "intensity_zone": zone, "tags": tags}


def is_hard_session(activity: dict[str, Any]) -> bool:
    label = activity.get("session_label")
    tags = activity.get("tags") or []
    minutes = (_num(activity.get("moving_time")) or 0.0) / 60.0
    return label in HARD_LABELS or (label == "long" and minutes >= 120) or "vert" in tags


def annotate_labels(combined: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for day in combined:
        for activity in day.get("activities") or []:
            if not isinstance(activity, dict):
                continue
            fields = label_activity(activity)
            activity.update(fields)
            counts[fields["session_label"]] = counts.get(fields["session_label"], 0) + 1
    return counts
