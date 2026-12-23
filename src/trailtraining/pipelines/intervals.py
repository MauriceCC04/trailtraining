from __future__ import annotations

import json
import logging
import os
from datetime import date, timedelta
from typing import Any, Optional

import requests

from trailtraining import config
from trailtraining.util.errors import (
    ConfigError,
    DataValidationError,
    ExternalServiceError,
    TrailTrainingError,
)
from trailtraining.util.http_retry import request_with_retry
from trailtraining.util.state import save_json

BASE_URL = os.getenv("INTERVALS_BASE_URL", "https://intervals.icu/api/v1")
_SESSION = requests.Session()
log = logging.getLogger(__name__)


def _env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if isinstance(value, str) else default


def _pick(obj: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in obj and obj[k] is not None:
            return obj[k]
    return default


def _to_int(v: Any, default: int = -1) -> int:
    if v is None:
        return default
    try:
        return int(float(v))
    except Exception:
        return default


def _auth_headers() -> dict[str, str]:
    bearer = _env_str("INTERVALS_ACCESS_TOKEN")
    if bearer:
        return {"Authorization": f"Bearer {bearer}"}

    runtime = config.current()
    api_key = _env_str("INTERVALS_API_KEY") or runtime.intervals_api_key

    if not api_key:
        raise ConfigError(
            message="Missing INTERVALS_API_KEY (or INTERVALS_ACCESS_TOKEN).",
            hint="Set INTERVALS_API_KEY in your profile env, or run `trailtraining doctor`.",
        )

    import base64

    basic = base64.b64encode(f"API_KEY:{api_key}".encode()).decode("ascii")
    return {"Authorization": f"Basic {basic}"}


def _request_with_retry(
    session: requests.Session, method: str, url: str, **kwargs: Any
) -> requests.Response:
    return request_with_retry(
        session,
        method,
        url,
        service_name="Intervals.icu",
        auth_hint=(
            "Check INTERVALS_API_KEY and INTERVALS_ATHLETE_ID in your profile "
            "(intervals.icu > Settings > Developer Settings)."
        ),
        **kwargs,
    )


def fetch_wellness(oldest: str, newest: str) -> list[dict[str, Any]]:
    athlete_id_env = _env_str("INTERVALS_ATHLETE_ID")
    runtime = config.current()
    athlete_id = athlete_id_env or runtime.intervals_athlete_id or "0"

    url = f"{BASE_URL}/athlete/{athlete_id}/wellness"
    params = {"oldest": oldest, "newest": newest}

    resp = _request_with_retry(
        _SESSION,
        "GET",
        url,
        params=params,
        headers={**_auth_headers(), "Accept": "application/json"},
    )

    try:
        data = resp.json()
    except Exception as err:
        raise ExternalServiceError(
            message="Intervals wellness JSON parse failed.",
            hint=f"HTTP {resp.status_code}: {resp.text[:300]}",
        ) from err

    if not isinstance(data, list):
        raise DataValidationError(
            message="Unexpected Intervals wellness response.",
            hint=f"Expected a list, got {type(data).__name__}.",
        )
    return data


def normalize_to_filtered_sleep(entry: dict[str, Any]) -> dict[str, Any]:
    day = str(_pick(entry, "id", "day", "date", "calendarDate", default=""))[:10]
    if not day:
        raise DataValidationError(
            message="Wellness entry missing date/id.",
            hint=str(entry)[:300],
        )

    sleep_secs = _to_int(_pick(entry, "sleepSecs", "sleep_seconds", "sleepTimeSeconds"))
    resting_hr = _to_int(_pick(entry, "restingHR", "restingHr", "restingHeartRate"))
    avg_hrv = _to_int(_pick(entry, "avgOvernightHrv", "hrv", "hrvRmssd", "rmssd"))

    out: dict[str, Any] = {
        "calendarDate": day,
        "sleepTimeSeconds": sleep_secs,
        "restingHeartRate": resting_hr,
        "avgOvernightHrv": avg_hrv,
    }
    out.update(_extra_wellness(entry))
    return out


# Subjective ratings in Intervals.icu use a 1-4 scale where 1 is best
# (soreness/fatigue/stress/injury: low -> extreme; mood: great -> grumpy;
# motivation: extreme -> low). Stored as-is; only included when present.
SUBJECTIVE_FIELDS = ("soreness", "fatigue", "stress", "mood", "motivation", "injury")


def _to_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # drop NaN


def _extra_wellness(entry: dict[str, Any]) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    weight = _to_float(entry.get("weight"))
    if weight is not None and 25.0 <= weight <= 250.0:
        extra["weightKg"] = round(weight, 2)
    sleep_score = _to_float(entry.get("sleepScore"))
    if sleep_score is not None and 0.0 <= sleep_score <= 100.0:
        extra["sleepScore"] = round(sleep_score, 1)
    sleep_quality = _to_float(entry.get("sleepQuality"))
    if sleep_quality is not None:
        extra["sleepQuality"] = int(sleep_quality)
    for field in SUBJECTIVE_FIELDS:
        value = _to_float(entry.get(field))
        if value is not None and 1.0 <= value <= 4.0:
            extra[field] = int(value)
    for src, dst in (("kcalConsumed", "kcalConsumed"), ("steps", "steps")):
        value = _to_float(entry.get(src))
        if value is not None and value >= 0:
            extra[dst] = int(value)
    return extra


def ensure_personal_stub(runtime: Optional[config.RuntimeConfig] = None) -> None:
    runtime = runtime or config.current()
    out_path = runtime.paths.prompting_directory / "formatted_personal_data.json"
    if out_path.exists():
        return

    stub: dict[str, dict[str, Any]] = {
        "userInfo": {},
        "biometricProfile": {},
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stub, f, indent=2)


CHUNK_DAYS = 180


def fetch_wellness_range(oldest: str, newest: str) -> list[dict[str, Any]]:
    """Fetch in blocks, so a long range can't come back cut short without us noticing."""
    first, last = date.fromisoformat(oldest), date.fromisoformat(newest)
    by_day: dict[str, dict[str, Any]] = {}
    start = first
    while start <= last:
        end = min(last, start + timedelta(days=CHUNK_DAYS - 1))
        for row in fetch_wellness(oldest=start.isoformat(), newest=end.isoformat()):
            record = normalize_to_filtered_sleep(row)
            by_day[record["calendarDate"]] = record
        start = end + timedelta(days=1)
    return [by_day[d] for d in sorted(by_day)]


def _newest_date(newest: Optional[str]) -> str:
    """The end date. A bare NEWEST from the shell is ignored: it silently froze the data."""
    today = date.today().isoformat()
    if newest:
        return newest
    pinned = _env_str("TRAILTRAINING_WELLNESS_NEWEST")
    if pinned:
        if pinned < today:
            log.warning(
                "TRAILTRAINING_WELLNESS_NEWEST=%s stops sleep data at that date; "
                "remove it to get newer days.",
                pinned,
            )
        return pinned
    if legacy := _env_str("NEWEST"):
        log.warning("Ignoring NEWEST=%s from your shell; fetching up to today.", legacy)
    return today


def _summary(rows: list[dict[str, Any]], newest: str) -> str:
    good = [
        r["calendarDate"]
        for r in rows
        if any(r.get(k, -1) > 0 for k in ("sleepTimeSeconds", "restingHeartRate"))
    ]
    if not good:
        return "⚠️  Intervals.icu returned no sleep or resting HR for this period."
    text = f"Sleep / resting HR: {len(good)} days, latest {good[-1]}"
    behind = (date.fromisoformat(newest) - date.fromisoformat(good[-1])).days
    if behind > 3:
        text = (
            f"⚠️  {text} ({behind} days old). If newer days show on intervals.icu, check that "
            "INTERVALS_ATHLETE_ID matches the ID under Settings > Developer Settings."
        )
    return text


# Activities, used where Strava's terms don't allow Strava data (the chat).
ACTIVITIES_FILE = "intervals_activities.json"
ACTIVITY_LOOKBACK_DAYS = 730
_ACTIVITY_FIELDS = (
    "id",
    "name",
    "start_date",
    "start_date_local",
    "type",
    "distance",
    "moving_time",
    "elapsed_time",
    "total_elevation_gain",
    "average_heartrate",
    "max_heartrate",
    "source",
)


def _is_strava(activity: dict[str, Any]) -> bool:
    return str(activity.get("source") or "").upper() == "STRAVA" or (
        "strava" in str(activity.get("_note") or "").lower()
    )


def fetch_activities(oldest: str, newest: str) -> tuple[list[dict[str, Any]], int]:
    """Activities Intervals.icu got from a watch or file, and how many came via Strava.

    Intervals.icu isn't allowed to pass Strava activities on: it returns only a stub for
    them. They are counted (to explain gaps) and never kept.
    """
    athlete_id = _env_str("INTERVALS_ATHLETE_ID") or config.current().intervals_athlete_id or "0"
    first, last = date.fromisoformat(oldest), date.fromisoformat(newest)
    kept: dict[str, dict[str, Any]] = {}
    from_strava: set[str] = set()
    start = first
    while start <= last:
        end = min(last, start + timedelta(days=CHUNK_DAYS - 1))
        resp = _request_with_retry(
            _SESSION,
            "GET",
            f"{BASE_URL}/athlete/{athlete_id}/activities",
            params={"oldest": start.isoformat(), "newest": f"{end.isoformat()}T23:59:59"},
            headers={**_auth_headers(), "Accept": "application/json"},
        )
        try:
            data = resp.json()
        except ValueError as err:
            raise ExternalServiceError(
                message="Intervals.icu sent activities in an unexpected format.",
                hint=f"HTTP {resp.status_code}: {resp.text[:300]}",
            ) from err
        if not isinstance(data, list):
            raise DataValidationError(
                message="Unexpected Intervals.icu activities response.",
                hint=f"Expected a list, got {type(data).__name__}.",
            )
        for row in data:
            if not isinstance(row, dict) or row.get("id") is None:
                continue
            if _is_strava(row):
                from_strava.add(str(row["id"]))
            elif row.get("start_date_local") and row.get("moving_time"):
                slim = {k: row.get(k) for k in _ACTIVITY_FIELDS}
                slim["sport_type"] = row.get("type")
                kept[str(row["id"])] = slim
        start = end + timedelta(days=1)
    return sorted(kept.values(), key=lambda a: str(a["start_date_local"])), len(from_strava)


def save_activities(newest: str) -> None:
    """Best effort: sleep data must not be lost because activities failed."""
    oldest = (date.fromisoformat(newest) - timedelta(days=ACTIVITY_LOOKBACK_DAYS)).isoformat()
    try:
        activities, from_strava = fetch_activities(oldest, newest)
    except (TrailTrainingError, requests.RequestException) as err:
        log.warning("Couldn't fetch activities from Intervals.icu for the chat: %s", err)
        return
    save_json(
        config.current().paths.processing_directory / ACTIVITIES_FILE,
        {"activities": activities, "from_strava": from_strava},
        compact=True,
    )
    text = f"Activities for the chat: {len(activities)} from your watch"
    if activities:
        text += f", {activities[0]['start_date_local'][:10]} to {activities[-1]['start_date_local'][:10]}"
    if from_strava:
        text += f" ({from_strava} more came via Strava and can't be used with AI)"
    print(text)


def _validate_ymd(s: str, name: str) -> str:
    s = (s or "").strip()
    try:
        date.fromisoformat(s)
    except ValueError as err:
        raise DataValidationError(
            message=f"{name} must be YYYY-MM-DD.",
            hint=f"Got {s!r}.",
        ) from err
    return s


def main(*, oldest: Optional[str] = None, newest: Optional[str] = None) -> None:
    runtime = config.current()
    config.ensure_directories(runtime)
    paths = runtime.paths

    newest_raw = _newest_date(newest)

    lookback_days = int(os.getenv("TRAILTRAINING_WELLNESS_LOOKBACK_DAYS", "200"))
    oldest_default = (date.today() - timedelta(days=lookback_days)).isoformat()
    oldest_raw = (
        oldest
        or os.getenv("TRAILTRAINING_WELLNESS_OLDEST")
        or os.getenv("OLDEST")
        or oldest_default
    )

    newest_v = _validate_ymd(newest_raw, "newest")
    oldest_v = _validate_ymd(oldest_raw, "oldest")

    if date.fromisoformat(oldest_v) > date.fromisoformat(newest_v):
        raise DataValidationError(
            message="oldest must be <= newest.",
            hint=f"Got {oldest_v} > {newest_v}.",
        )

    print(f"Fetching Intervals wellness {oldest_v} -> {newest_v} ...")
    normalized = fetch_wellness_range(oldest_v, newest_v)

    out = paths.processing_directory / "filtered_sleep.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(normalized, f, indent=4)

    ensure_personal_stub(runtime)
    print(f"Intervals wellness saved: {out}")
    print(_summary(normalized, newest_v))
    save_activities(newest_v)
