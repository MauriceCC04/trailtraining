"""Effort scoring: how hard each activity was, in "effort-hours".

1.0 effort-hour = one hour of easy aerobic effort.

Heart-rate based (preferred)
    Intensity is measured as a fraction of the athlete's heart-rate reserve,
    ``x = (avg_hr - resting_hr) / (max_hr - resting_hr)``, and weighted with
    Banister's TRIMP curve ``w(x) = x * 0.64 * exp(1.92 * x)``, which rises
    steeply with intensity. The weight is divided by the weight at an easy
    aerobic reference intensity (65% of HR reserve), so:

        easy run (x~0.65)       -> ~1.0 effort-hour per hour
        threshold (x~0.88)      -> ~2.1
        VO2max work (x~0.95)    -> ~2.6
        recovery jog (x~0.50)   -> ~0.6

    The previous model divided each activity's average HR by *that activity's*
    peak HR, so a steady easy run (avg close to its own max) scored harder than
    an interval session (big gap between avg and peak).

Sport defaults (no heart rate)
    Activities without HR get a per-sport factor that assumes easy-to-moderate
    effort on the same scale, instead of counting roughly half as much as
    activities with HR.

The athlete's max and resting HR come from the profile
(``TRAILTRAINING_MAX_HR`` / ``TRAILTRAINING_RESTING_HR``) when set; otherwise
max HR is estimated from activity peaks (98th percentile, which ignores a
single sensor spike) and resting HR from recent wellness data.
"""

from __future__ import annotations

import math
import os
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Optional

EFFORT_MODEL_VERSION = 2

# Banister TRIMP weighting (generic coefficients).
_TRIMP_A = 0.64
_TRIMP_B = 1.92
REFERENCE_INTENSITY = 0.65  # fraction of HR reserve treated as "easy aerobic" (1.0)

MIN_FACTOR = 0.1
MAX_FACTOR = 3.0

# Plausible ranges for user-provided or estimated values.
MAX_HR_RANGE = (120.0, 230.0)
RESTING_HR_RANGE = (30.0, 100.0)
MIN_HR_RESERVE = 40.0
MIN_ACTIVITIES_FOR_MAX_ESTIMATE = 5
MIN_DAYS_FOR_RESTING_ESTIMATE = 5
RESTING_HR_LOOKBACK_DAYS = 60
# Swain et al.: %HRR ~= (%HRmax - 37) / 63, i.e. resting ~= 0.37 * max as a last resort.
_RESTING_FRACTION_OF_MAX = 0.37

# Effort-hours per hour for activities without heart rate, assuming easy-to-moderate
# effort. Keys are Strava sport_type / type values.
SPORT_DEFAULT_FACTORS: dict[str, float] = {
    "Run": 1.0,
    "TrailRun": 1.1,
    "VirtualRun": 1.0,
    "Ride": 0.8,
    "GravelRide": 0.85,
    "MountainBikeRide": 0.9,
    "VirtualRide": 0.85,
    "EBikeRide": 0.4,
    "EMountainBikeRide": 0.5,
    "Swim": 1.0,
    "Walk": 0.45,
    "Hike": 0.75,
    "NordicSki": 1.0,
    "BackcountrySki": 0.9,
    "AlpineSki": 0.5,
    "Rowing": 1.0,
    "VirtualRow": 1.0,
    "Elliptical": 0.8,
    "StairStepper": 0.9,
    "WeightTraining": 0.6,
    "Workout": 0.7,
    "Crossfit": 0.9,
    "HighIntensityIntervalTraining": 1.0,
    "RockClimbing": 0.7,
    "Yoga": 0.3,
    "Pilates": 0.4,
}
DEFAULT_SPORT_FACTOR = 0.8


def _trimp_weight(x: float) -> float:
    return x * _TRIMP_A * math.exp(_TRIMP_B * x)


_REFERENCE_WEIGHT = _trimp_weight(REFERENCE_INTENSITY)


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _in_range(value: Optional[float], bounds: tuple[float, float]) -> Optional[float]:
    if value is None:
        return None
    lo, hi = bounds
    return value if lo <= value <= hi else None


def _env_number(env: Mapping[str, str], name: str) -> Optional[float]:
    raw = (env.get(name) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


@dataclass(frozen=True)
class HeartRateProfile:
    max_hr: Optional[float]
    resting_hr: Optional[float]
    max_hr_source: str = "unknown"
    resting_hr_source: str = "unknown"
    max_hr_sample_size: int = 0

    @property
    def usable(self) -> bool:
        return (
            self.max_hr is not None
            and self.resting_hr is not None
            and self.max_hr - self.resting_hr >= MIN_HR_RESERVE
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["usable"] = self.usable
        return out

    def describe(self) -> str:
        if self.max_hr is None:
            return "unknown (no heart-rate data yet)"
        parts = [f"max {round(self.max_hr)} bpm ({self.max_hr_source})"]
        if self.resting_hr is not None:
            parts.append(f"resting {round(self.resting_hr)} bpm ({self.resting_hr_source})")
        return ", ".join(parts)


def _percentile_nearest_rank(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def estimate_hr_profile(
    activities: Iterable[Mapping[str, Any]],
    resting_hr_values: Iterable[Any] = (),
    *,
    env: Optional[Mapping[str, str]] = None,
) -> HeartRateProfile:
    """Work out max and resting HR from the profile, activities and wellness data.

    ``resting_hr_values`` should be the most recent daily resting HR readings
    (any order); values outside a plausible range or -1 sentinels are ignored.
    """
    env = os.environ if env is None else env

    # Max HR
    max_hr = _in_range(_env_number(env, "TRAILTRAINING_MAX_HR"), MAX_HR_RANGE)
    max_source = "profile" if max_hr is not None else "unknown"
    peaks = [
        v
        for a in activities
        if (v := _in_range(_num(a.get("max_heartrate")), MAX_HR_RANGE)) is not None
    ]
    if max_hr is None and len(peaks) >= MIN_ACTIVITIES_FOR_MAX_ESTIMATE:
        max_hr = _percentile_nearest_rank(peaks, 98)
        max_source = f"estimated from {len(peaks)} activities"

    # Resting HR
    resting = _in_range(_env_number(env, "TRAILTRAINING_RESTING_HR"), RESTING_HR_RANGE)
    resting_source = "profile" if resting is not None else "unknown"
    if resting is None:
        recent = [
            v
            for raw in resting_hr_values
            if (v := _in_range(_num(raw), RESTING_HR_RANGE)) is not None
        ]
        if len(recent) >= MIN_DAYS_FOR_RESTING_ESTIMATE:
            resting = float(statistics.median(recent))
            resting_source = f"median of {len(recent)} recent days"
        elif max_hr is not None:
            resting = round(max_hr * _RESTING_FRACTION_OF_MAX)
            resting_source = "estimated from max HR"

    return HeartRateProfile(
        max_hr=max_hr,
        resting_hr=resting,
        max_hr_source=max_source,
        resting_hr_source=resting_source,
        max_hr_sample_size=len(peaks),
    )


def hr_reserve_fraction(avg_hr: float, profile: HeartRateProfile) -> Optional[float]:
    if not profile.usable or profile.max_hr is None or profile.resting_hr is None:
        return None
    x = (avg_hr - profile.resting_hr) / (profile.max_hr - profile.resting_hr)
    return min(1.0, max(0.0, x))


def hr_effort_factor(avg_hr: float, profile: HeartRateProfile) -> Optional[float]:
    x = hr_reserve_fraction(avg_hr, profile)
    if x is None:
        return None
    return min(MAX_FACTOR, max(MIN_FACTOR, _trimp_weight(x) / _REFERENCE_WEIGHT))


def sport_default_factor(activity: Mapping[str, Any]) -> float:
    for key in ("sport_type", "type"):
        sport = activity.get(key)
        if isinstance(sport, str) and sport in SPORT_DEFAULT_FACTORS:
            return SPORT_DEFAULT_FACTORS[sport]
    return DEFAULT_SPORT_FACTOR


# Zone edges as a share of HR reserve (kept in sync with analysis.labels).
_ZONE_EDGES = (("recovery", 0.55), ("easy", 0.72), ("moderate", 0.82))
_HIST_BIN_BPM = 5


def _zone_for(x: float) -> str:
    for name, upper in _ZONE_EDGES:
        if x < upper:
            return name
    return "hard"


def histogram_effort(
    histogram: Mapping[str, Any], profile: HeartRateProfile
) -> Optional[dict[str, Any]]:
    """Time-weighted TRIMP from a heart-rate histogram ({bin_start_bpm: seconds})."""
    if not profile.usable or profile.max_hr is None or profile.resting_hr is None:
        return None
    total = weighted = x_sum = 0.0
    zones = {"recovery": 0.0, "easy": 0.0, "moderate": 0.0, "hard": 0.0}
    for key, secs in histogram.items():
        try:
            bpm = float(key) + _HIST_BIN_BPM / 2.0
            seconds = float(secs)
        except (TypeError, ValueError):
            continue
        if seconds <= 0:
            continue
        x = min(1.0, max(0.0, (bpm - profile.resting_hr) / (profile.max_hr - profile.resting_hr)))
        total += seconds
        weighted += seconds * _trimp_weight(x) / _REFERENCE_WEIGHT
        x_sum += seconds * x
        zones[_zone_for(x)] += seconds
    if total < 300:  # under 5 minutes of usable samples: not reliable
        return None
    return {
        "factor": min(MAX_FACTOR, max(MIN_FACTOR, weighted / total)),
        "intensity": x_sum / total,
        "zones": {k: round(v) for k, v in zones.items()},
    }


def score_activity(activity: Mapping[str, Any], profile: HeartRateProfile) -> dict[str, Any]:
    """Return the effort fields stored on each activity in combined_summary.json."""
    moving = _num(activity.get("moving_time"))
    hours = moving / 3600.0 if moving and moving > 0 else 0.0

    factor: Optional[float] = None
    intensity: Optional[float] = None
    zones: Optional[dict[str, int]] = None
    basis = "sport_default"

    histogram = activity.get("hr_histogram")
    if isinstance(histogram, Mapping) and histogram:
        scored = histogram_effort(histogram, profile)
        if scored is not None:
            factor, intensity, zones = scored["factor"], scored["intensity"], scored["zones"]
            basis = "heart_rate_stream"

    if factor is None:
        avg_hr = _in_range(_num(activity.get("average_heartrate")), (30.0, 240.0))
        if avg_hr is not None:
            intensity = hr_reserve_fraction(avg_hr, profile)
            factor = hr_effort_factor(avg_hr, profile)
            basis = "heart_rate"

    if factor is None:
        factor = sport_default_factor(activity)
        basis = "sport_default"
        intensity = None

    out: dict[str, Any] = {
        "training_load_hours": round(hours * factor, 4),
        "load_factor": round(factor, 3),
        "load_basis": basis,
        "intensity_hrr": round(intensity, 3) if intensity is not None else None,
    }
    if zones is not None:
        out["hr_zone_seconds"] = zones
    return out


def annotate_combined(
    combined: list[dict[str, Any]],
    *,
    env: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Score every activity in ``combined`` in place; return the model summary.

    The summary is stored in combined_rollups.json under ``effort_model``.
    """
    activities = [
        a for day in combined for a in (day.get("activities") or []) if isinstance(a, dict)
    ]

    resting_values: list[Any] = []
    for day in reversed(combined[-RESTING_HR_LOOKBACK_DAYS:]):
        sleep = day.get("sleep")
        if isinstance(sleep, dict):
            resting_values.append(sleep.get("restingHeartRate"))

    profile = estimate_hr_profile(activities, resting_values, env=env)

    counts = {"heart_rate_stream": 0, "heart_rate": 0, "sport_default": 0}
    for activity in activities:
        activity.pop("hr_zone_seconds", None)
        fields = score_activity(activity, profile)
        activity.update(fields)
        counts[fields["load_basis"]] += 1

    return {
        "version": EFFORT_MODEL_VERSION,
        "unit": "effort-hours (1.0 = one hour of easy aerobic effort)",
        "method": "TRIMP-weighted heart-rate reserve; per-sport default without HR",
        "heart_rate_profile": profile.to_dict(),
        "activities_scored": counts,
    }
