"""Heart-rate histograms from second-by-second recordings (Strava or Intervals.icu).

Average heart rate hides interval sessions (hard reps averaged with easy
recoveries). With the per-second heart-rate stream we store a compact
histogram (seconds spent in each 5-bpm bin) on each activity; the effort model
then scores time at each intensity.

Strava allows about 100 requests per 15 minutes, so histograms are filled in
gradually: new activities first, then a limited backfill per run. A rate limit
or error simply stops the backfill until the next run.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any, Optional

import requests

log = logging.getLogger(__name__)

STRAVA_API_BASE = "https://www.strava.com/api/v3"
BIN_BPM = 5
MAX_GAP_SECONDS = 30  # longer gaps are pauses or dropouts, not time at that HR
DEFAULT_PER_RUN = 40


def streams_enabled() -> bool:
    return (os.getenv("TRAILTRAINING_STRAVA_STREAMS", "1").strip().lower()) not in {
        "0",
        "false",
        "no",
        "off",
    }


def per_run_limit(default: int = DEFAULT_PER_RUN) -> int:
    raw = (os.getenv("TRAILTRAINING_STRAVA_STREAMS_PER_RUN") or "").strip()
    try:
        return max(0, int(raw)) if raw else default
    except ValueError:
        return default


def histogram_from_streams(time_s: list[Any], heartrate: list[Any]) -> dict[str, int]:
    bins: dict[int, float] = {}
    n = min(len(time_s), len(heartrate))
    for i in range(1, n):
        t0, t1, hr = time_s[i - 1], time_s[i], heartrate[i]
        if not all(isinstance(v, (int, float)) for v in (t0, t1, hr)):
            continue
        dt = float(t1) - float(t0)
        if dt <= 0 or dt > MAX_GAP_SECONDS or not (30 <= hr <= 240):
            continue
        b = int(hr // BIN_BPM * BIN_BPM)
        bins[b] = bins.get(b, 0.0) + dt
    return {str(k): round(v) for k, v in sorted(bins.items()) if round(v) > 0}


class RateLimited(Exception):
    pass


def fetch_hr_histogram(
    session: requests.Session, access_token: str, activity_id: Any
) -> Optional[dict[str, int]]:
    resp = session.get(
        f"{STRAVA_API_BASE}/activities/{activity_id}/streams",
        headers={"Authorization": f"Bearer {access_token}"},
        params={"keys": "time,heartrate", "key_by_type": "true"},
        timeout=30,
    )
    if resp.status_code == 429:
        raise RateLimited()
    if resp.status_code == 404:
        return {}  # deleted or private: don't ask again
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        return {}
    time_s = (data.get("time") or {}).get("data") or []
    heartrate = (data.get("heartrate") or {}).get("data") or []
    return histogram_from_streams(time_s, heartrate)


def carry_over_histograms(existing: list[dict[str, Any]], merged: list[dict[str, Any]]) -> None:
    """Keep histograms when an activity is re-fetched (Strava summaries don't include them)."""
    known = {a.get("id"): a["hr_histogram"] for a in existing if "hr_histogram" in a}
    for a in merged:
        if "hr_histogram" not in a and a.get("id") in known:
            a["hr_histogram"] = known[a.get("id")]


def fill_histograms(
    fetch: Callable[[Any], Optional[dict[str, int]]],
    activities: list[dict[str, Any]],
    *,
    limit: Optional[int] = None,
) -> dict[str, int]:
    """Fetch missing histograms in place, newest first. Returns counts."""
    limit = per_run_limit() if limit is None else limit
    todo = [
        a
        for a in activities
        if "hr_histogram" not in a
        and isinstance(a.get("average_heartrate"), (int, float))
        and a.get("id") is not None
    ]
    todo.sort(key=lambda a: str(a.get("start_date") or ""), reverse=True)
    fetched = failed = 0
    for activity in todo[:limit]:
        try:
            hist = fetch(activity["id"])
        except RateLimited:
            log.info("Rate limit reached; remaining heart-rate details next time.")
            break
        except (requests.RequestException, ValueError) as err:
            failed += 1
            log.debug("Heart-rate stream for %s failed: %s", activity.get("id"), err)
            if failed >= 3:
                break
            continue
        if hist is not None:
            activity["hr_histogram"] = hist
            fetched += 1
    remaining = sum(
        1
        for a in activities
        if "hr_histogram" not in a and isinstance(a.get("average_heartrate"), (int, float))
    )
    return {"fetched": fetched, "remaining": remaining}
