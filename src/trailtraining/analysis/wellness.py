"""Helpers for daily wellness values stored under ``day["sleep"]``.

Missing values may be ``None`` or the legacy ``-1`` sentinel.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Optional

# Intervals.icu subjective ratings: 1 (best) .. 4 (worst).
SUBJECTIVE_FIELDS = ("soreness", "fatigue", "stress", "mood", "motivation", "injury")
SUBJECTIVE_LABELS = {
    "soreness": ("low", "average", "high", "extreme"),
    "fatigue": ("low", "average", "high", "extreme"),
    "stress": ("low", "average", "high", "extreme"),
    "mood": ("great", "good", "ok", "grumpy"),
    "motivation": ("extreme", "high", "average", "low"),
    "injury": ("none", "niggle", "poor", "injured"),
}


def wellness_value(day: dict[str, Any], key: str) -> Optional[float]:
    sleep = day.get("sleep")
    if not isinstance(sleep, dict):
        return None
    v = sleep.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    if not math.isfinite(f) or f == -1:
        return None
    return f


def subjective_strain(day: dict[str, Any]) -> Optional[float]:
    """Mean of the day's subjective ratings mapped to 0 (best) .. 1 (worst)."""
    values = [
        (v - 1.0) / 3.0
        for field in SUBJECTIVE_FIELDS
        if (v := wellness_value(day, field)) is not None and 1.0 <= v <= 4.0
    ]
    return sum(values) / len(values) if values else None


def mean_or_none(values: list[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def median_or_none(values: list[float]) -> Optional[float]:
    return float(statistics.median(values)) if values else None


def latest_weight_kg(combined: list[dict[str, Any]], *, lookback_days: int = 28) -> Optional[float]:
    """Median of the most recent weight readings (robust to one bad weigh-in)."""
    recent = [
        w
        for day in combined[-lookback_days:]
        if (w := wellness_value(day, "weightKg")) is not None and 25.0 <= w <= 250.0
    ]
    return round(float(statistics.median(recent[-7:])), 1) if recent else None
