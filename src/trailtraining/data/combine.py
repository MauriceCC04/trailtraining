from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

from trailtraining import activity_source, config
from trailtraining.analysis.labels import annotate_labels
from trailtraining.data.personal_profile import build_formatted_personal_profile
from trailtraining.metrics.effort import annotate_combined
from trailtraining.metrics.load_pattern import build_load_pattern
from trailtraining.metrics.training_load import (
    activity_training_load_hours,
    latest_atl_ctl_tsb,
)
from trailtraining.util.dates import _as_date
from trailtraining.util.state import load_json, save_json


def _goal_families() -> list[str]:
    """Sports of the profile's goals: other sports are labelled cross-training."""
    from trailtraining.goal import active_goals

    fams = active_goals().families()
    # Running goals keep hiking as specific (and vice versa).
    if "run" in fams and "hike" not in fams:
        fams.append("hike")
    return fams


def _extract_sleep_date(entry: dict[str, Any]) -> Optional[str]:
    """
    Garmin/Intervals filtered_sleep.json uses 'calendarDate' (YYYY-MM-DD).
    Be tolerant of other key names and nested dailySleepDTO.
    """
    for k in ("calendarDate", "date", "day", "calendar_date", "id"):
        v = entry.get(k)
        if isinstance(v, str) and len(v) >= 10:
            return v[:10]

    dto = entry.get("dailySleepDTO")
    if isinstance(dto, dict):
        v = dto.get("calendarDate") or dto.get("date") or dto.get("day")
        if isinstance(v, str) and len(v) >= 10:
            return v[:10]

    return None


def _date_key_from_activity(a: dict[str, Any]) -> Optional[str]:
    s = a.get("start_date_local") or a.get("start_date")
    if not isinstance(s, str) or len(s) < 10:
        return None
    return s[:10]


def _load_sleep_by_date(path: str) -> dict[str, dict[str, Any]]:
    raw = load_json(path, default=None)
    if raw is None:
        return {}

    if isinstance(raw, dict):
        out_by_date: dict[str, dict[str, Any]] = {}
        for k, v in raw.items():
            if isinstance(k, str) and len(k) >= 10 and isinstance(v, dict):
                out_by_date[k[:10]] = v
        return out_by_date

    if isinstance(raw, list):
        list_out: dict[str, dict[str, Any]] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            d = _extract_sleep_date(item)
            if d:
                list_out[d] = item
        return list_out

    return {}


def _load_activities_by_date(path: str) -> dict[str, list[dict[str, Any]]]:
    raw = load_json(path, default=[])
    return _activities_by_date(raw) if isinstance(raw, list) else {}


def _activities_by_date(raw: list[Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in raw:
        if not isinstance(a, dict):
            continue
        d = _date_key_from_activity(a)
        if d:
            out[d].append(a)
    return out


def _compute_rollup(
    combined: list[dict[str, Any]],
    *,
    end_date: date,
    window_days: int,
) -> dict[str, Any]:
    start_date = end_date - timedelta(days=window_days - 1)

    total_distance_m = 0.0
    total_elev_m = 0.0
    total_moving_s = 0.0
    total_training_load_h = 0.0

    hr_sum = 0.0
    hr_n = 0
    activity_count = 0

    sports: Counter[str] = Counter()
    sleep_days_with_data = 0

    by_sport: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "count": 0.0,
            "distance_m": 0.0,
            "elev_m": 0.0,
            "moving_s": 0.0,
            "training_load_h": 0.0,
        }
    )

    for day_obj in combined:
        d_str = day_obj.get("date")
        if not isinstance(d_str, str):
            continue
        d = _as_date(d_str)
        if not d or d < start_date or d > end_date:
            continue

        sleep = day_obj.get("sleep")
        if isinstance(sleep, dict) and any(
            isinstance(sleep.get(k), (int, float)) and sleep[k] > 0
            for k in ("sleepTimeSeconds", "restingHeartRate", "avgOvernightHrv")
        ):
            sleep_days_with_data += 1

        acts = day_obj.get("activities") or []
        if not isinstance(acts, list):
            continue

        for a in acts:
            if not isinstance(a, dict):
                continue

            activity_count += 1
            sport = str(a.get("sport_type") or a.get("type") or "unknown")
            sports[sport] += 1
            by_sport[sport]["count"] += 1.0

            dist = a.get("distance")
            if isinstance(dist, (int, float)):
                total_distance_m += float(dist)
                by_sport[sport]["distance_m"] += float(dist)

            elev = a.get("total_elevation_gain")
            if isinstance(elev, (int, float)):
                total_elev_m += float(elev)
                by_sport[sport]["elev_m"] += float(elev)

            mv = a.get("moving_time")
            if isinstance(mv, (int, float)):
                total_moving_s += float(mv)
                by_sport[sport]["moving_s"] += float(mv)

            tl_h = float(activity_training_load_hours(a))
            if tl_h > 0:
                total_training_load_h += tl_h
                by_sport[sport]["training_load_h"] += tl_h

            hr = a.get("average_heartrate")
            if isinstance(hr, (int, float)):
                hr_sum += float(hr)
                hr_n += 1

    avg_hr = (hr_sum / hr_n) if hr_n else None

    by_sport_out: dict[str, Any] = {}
    for sport, agg in by_sport.items():
        by_sport_out[sport] = {
            "count": int(agg["count"]),
            "distance_km": round(float(agg["distance_m"]) / 1000.0, 3),
            "total_elevation_m": round(float(agg["elev_m"]), 1),
            "total_moving_time_hours": round(float(agg["moving_s"]) / 3600.0, 3),
            "training_load_hours": round(float(agg["training_load_h"]), 3),
        }

    return {
        "window_days": window_days,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "activities": {
            "count": activity_count,
            "total_distance_km": round(total_distance_m / 1000.0, 3),
            "total_elevation_m": round(total_elev_m, 1),
            "total_moving_time_hours": round(total_moving_s / 3600.0, 3),
            "total_training_load_hours": round(total_training_load_h, 3),
            "average_heartrate_mean": (round(avg_hr, 2) if avg_hr is not None else None),
            "count_by_sport": dict(sports),
            "by_sport": by_sport_out,
        },
        "sleep_days_with_data": sleep_days_with_data,
    }


def main() -> None:
    runtime = config.current()
    config.ensure_directories(runtime)
    paths = runtime.paths

    sleep_path = paths.processing_directory / "filtered_sleep.json"
    source = activity_source.resolve(paths.processing_directory)

    sleep_by_date = _load_sleep_by_date(str(sleep_path))
    activities_by_date = _activities_by_date(
        activity_source.load_activities(source, paths.processing_directory)
    )

    print(f"Loaded sleep days: {len(sleep_by_date)} from {sleep_path}")
    print(activity_source.describe(source, paths.processing_directory))

    all_dates = sorted(set(sleep_by_date.keys()) | set(activities_by_date.keys()))
    combined: list[dict[str, Any]] = []

    for d in all_dates:
        combined.append(
            {
                "date": d,
                "sleep": sleep_by_date.get(d),
                "activities": activities_by_date.get(d, []),
            }
        )

    # Score each activity's effort once, here, so every report uses the same numbers.
    effort_model = annotate_combined(combined)
    effort_model["session_labels"] = annotate_labels(combined, _goal_families())
    hr_profile = effort_model["heart_rate_profile"]
    scored = effort_model["activities_scored"]
    by_hr = scored["heart_rate"] + scored["heart_rate_stream"]
    if by_hr or scored["sport_default"]:
        if hr_profile.get("usable"):
            detail = (
                f" ({scored['heart_rate_stream']} with second-by-second detail)"
                if scored["heart_rate_stream"]
                else ""
            )
            print(
                f"Effort scoring: {by_hr} activities by heart rate{detail} "
                f"(max {round(hr_profile['max_hr'])}, resting {round(hr_profile['resting_hr'])}), "
                f"{scored['sport_default']} by sport default"
            )
        else:
            print(
                "Effort scoring: no usable heart-rate profile yet; using sport defaults. "
                "Set TRAILTRAINING_MAX_HR / TRAILTRAINING_RESTING_HR in your profile to improve it."
            )

    out_summary = paths.prompting_directory / "combined_summary.json"
    save_json(out_summary, combined, compact=True)

    out_rollups = paths.prompting_directory / "combined_rollups.json"
    rollups_written = False

    if combined:
        last_date = _as_date(combined[-1]["date"])
        if last_date:
            rollups = {
                "generated_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
                "windows": {
                    "7": _compute_rollup(combined, end_date=last_date, window_days=7),
                    "28": _compute_rollup(combined, end_date=last_date, window_days=28),
                },
            }

            load_model = latest_atl_ctl_tsb(combined)
            if load_model is not None:
                rollups["load_model"] = load_model
            rollups["effort_model"] = effort_model
            rollups["activity_source"] = source.name
            pattern = build_load_pattern(combined, today=date.today(), families=_goal_families())
            if pattern is not None:
                rollups["load_pattern"] = pattern

            save_json(out_rollups, rollups, compact=True)
            rollups_written = True

    personal_path = paths.prompting_directory / "formatted_personal_data.json"
    build_formatted_personal_profile(
        combined_summary_path=str(out_summary),
        output_path=str(personal_path),
        base_personal_path=str(personal_path),
    )

    print(f"Wrote: {out_summary}")
    if rollups_written:
        print(f"Wrote: {out_rollups}")
    else:
        print(f"Skipped rollups: no dated combined data available for {out_rollups}")
    print(f"Wrote: {personal_path}")


if __name__ == "__main__":
    main()
