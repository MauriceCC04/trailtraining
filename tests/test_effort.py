from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest
from trailtraining.metrics.effort import (
    DEFAULT_SPORT_FACTOR,
    HeartRateProfile,
    annotate_combined,
    estimate_hr_profile,
    hr_effort_factor,
    score_activity,
    sport_default_factor,
)
from trailtraining.metrics.training_load import (
    activity_load_factor,
    activity_training_load_hours,
)

PROFILE = HeartRateProfile(max_hr=190, resting_hr=50, max_hr_source="profile")


def _act(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"sport_type": "Run", "moving_time": 3600}
    base.update(kw)
    return base


# --- the bug this fixes -------------------------------------------------------


def test_intervals_score_harder_than_a_steady_easy_run() -> None:
    easy = _act(average_heartrate=140, max_heartrate=150)  # avg close to its own peak
    intervals = _act(average_heartrate=155, max_heartrate=185)  # big avg-to-peak gap

    # Old model: average HR divided by the activity's own peak -> easy run scored harder.
    legacy_easy = activity_load_factor({k: v for k, v in easy.items()})
    legacy_intervals = activity_load_factor({k: v for k, v in intervals.items()})
    assert legacy_easy > legacy_intervals

    new_easy = score_activity(easy, PROFILE)
    new_intervals = score_activity(intervals, PROFILE)
    assert new_intervals["load_factor"] > new_easy["load_factor"]
    assert new_easy["load_basis"] == new_intervals["load_basis"] == "heart_rate"


def test_activities_without_heart_rate_are_on_the_same_scale() -> None:
    easy_hr = score_activity(_act(average_heartrate=141), PROFILE)  # ~65% of HR reserve
    no_hr = score_activity(_act(), PROFILE)

    assert easy_hr["load_factor"] == pytest.approx(1.0, abs=0.05)
    assert no_hr["load_basis"] == "sport_default"
    assert no_hr["load_factor"] == pytest.approx(1.0)
    # Previously HR activities counted ~2.2x per hour and non-HR 1.0x.
    assert no_hr["training_load_hours"] == pytest.approx(easy_hr["training_load_hours"], rel=0.1)


@pytest.mark.parametrize(
    ("avg_hr", "lo", "hi"),
    [
        (120, 0.5, 0.7),  # recovery (50% HRR)
        (141, 0.95, 1.05),  # easy aerobic (65%)
        (173, 2.0, 2.2),  # threshold (88%)
        (183, 2.5, 2.7),  # VO2max (95%)
    ],
)
def test_effort_curve(avg_hr: float, lo: float, hi: float) -> None:
    factor = hr_effort_factor(avg_hr, PROFILE)
    assert factor is not None and lo <= factor <= hi


def test_factor_is_clamped() -> None:
    assert hr_effort_factor(40, PROFILE) == pytest.approx(0.1)  # below resting
    assert hr_effort_factor(250, PROFILE) == pytest.approx(3.0, abs=0.02)


@pytest.mark.parametrize(
    ("activity", "expected"),
    [
        ({"sport_type": "Walk"}, 0.45),
        ({"sport_type": "TrailRun"}, 1.1),
        ({"type": "Ride"}, 0.8),
        ({"sport_type": "Unknown", "type": "Yoga"}, 0.3),
        ({"sport_type": "Kitesurf"}, DEFAULT_SPORT_FACTOR),
    ],
)
def test_sport_defaults(activity: dict[str, Any], expected: float) -> None:
    assert sport_default_factor(activity) == pytest.approx(expected)


# --- heart-rate profile -------------------------------------------------------


def test_profile_values_win(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {"TRAILTRAINING_MAX_HR": "186", "TRAILTRAINING_RESTING_HR": "44"}
    profile = estimate_hr_profile([_act(max_heartrate=200)] * 10, [60] * 10, env=env)

    assert (profile.max_hr, profile.resting_hr) == (186, 44)
    assert profile.max_hr_source == profile.resting_hr_source == "profile"


def test_max_hr_estimate_ignores_a_single_sensor_spike() -> None:
    peaks = [_act(max_heartrate=175 + (i % 10)) for i in range(50)] + [_act(max_heartrate=228)]
    profile = estimate_hr_profile(peaks, [48] * 10, env={})

    assert profile.max_hr == 184
    assert profile.max_hr_source == "estimated from 51 activities"
    assert profile.resting_hr == 48
    assert profile.resting_hr_source == "median of 10 recent days"
    assert profile.usable


def test_not_enough_data_means_no_profile() -> None:
    profile = estimate_hr_profile([_act(max_heartrate=180)] * 3, [], env={})
    assert profile.max_hr is None
    assert not profile.usable
    assert score_activity(_act(average_heartrate=150), profile)["load_basis"] == "sport_default"


def test_resting_falls_back_to_fraction_of_max_and_ignores_sentinels() -> None:
    profile = estimate_hr_profile([_act(max_heartrate=190)] * 6, [-1, -1, 52], env={})
    assert profile.resting_hr == 70  # 0.37 * 190
    assert profile.resting_hr_source == "estimated from max HR"


@pytest.mark.parametrize("bad", ["abc", "300", "", "0"])
def test_invalid_profile_values_are_ignored(bad: str) -> None:
    profile = estimate_hr_profile(
        [_act(max_heartrate=180)] * 6, [50] * 6, env={"TRAILTRAINING_MAX_HR": bad}
    )
    assert profile.max_hr == 180
    assert profile.max_hr_source.startswith("estimated")


# --- integration ---------------------------------------------------------------


def _combined() -> list[dict[str, Any]]:
    days: list[dict[str, Any]] = []
    for i in range(1, 11):
        days.append(
            {
                "date": f"2026-03-{i:02d}",
                "sleep": {"restingHeartRate": 50},
                "activities": [_act(average_heartrate=141, max_heartrate=178 + (i % 3))],
            }
        )
    days[-1]["activities"].append({"sport_type": "Walk", "moving_time": 1800})
    return days


def test_annotate_combined_stores_scores_used_by_every_report() -> None:
    combined = _combined()

    model = annotate_combined(combined, env={})

    assert model["activities_scored"] == {
        "heart_rate_stream": 0,
        "heart_rate": 10,
        "sport_default": 1,
    }
    assert model["heart_rate_profile"]["usable"] is True
    walk = combined[-1]["activities"][1]
    assert walk["load_basis"] == "sport_default"
    assert walk["training_load_hours"] == pytest.approx(0.225)
    # Downstream functions read the stored value instead of recomputing.
    assert activity_training_load_hours(walk) == pytest.approx(0.225)
    run = combined[0]["activities"][0]
    assert activity_training_load_hours(run) == pytest.approx(run["training_load_hours"])


def test_legacy_activities_still_use_old_formula() -> None:
    legacy = _act(average_heartrate=150, max_heartrate=180)
    assert activity_training_load_hours(legacy) == pytest.approx(0.5 + 2.0 * 150 / 180)


def test_combine_main_writes_effort_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    from trailtraining.data import combine as combine_mod

    processing, prompting = tmp_path / "processing", tmp_path / "prompting"
    processing.mkdir()
    prompting.mkdir()
    (processing / "filtered_sleep.json").write_text(
        json.dumps(
            [{"calendarDate": f"2026-03-{i:02d}", "restingHeartRate": 50} for i in range(1, 8)]
        ),
        encoding="utf-8",
    )
    (processing / "strava_activities.json").write_text(
        json.dumps(
            [
                {
                    "id": i,
                    "start_date_local": f"2026-03-{i:02d}T08:00:00",
                    "sport_type": "Run",
                    "moving_time": 3600,
                    "average_heartrate": 141,
                    "max_heartrate": 180,
                }
                for i in range(1, 8)
            ]
        ),
        encoding="utf-8",
    )
    runtime = types.SimpleNamespace(
        paths=types.SimpleNamespace(processing_directory=processing, prompting_directory=prompting)
    )
    monkeypatch.setattr(combine_mod.config, "ensure_directories", lambda runtime=None: None)
    monkeypatch.setattr(combine_mod.config, "current", lambda: runtime)
    monkeypatch.setattr(combine_mod, "build_formatted_personal_profile", lambda **kwargs: None)
    monkeypatch.delenv("TRAILTRAINING_MAX_HR", raising=False)
    monkeypatch.delenv("TRAILTRAINING_RESTING_HR", raising=False)

    combine_mod.main()

    rollups = json.loads((prompting / "combined_rollups.json").read_text())
    model = rollups["effort_model"]
    assert model["activities_scored"]["heart_rate"] == 7
    summary = json.loads((prompting / "combined_summary.json").read_text())
    assert summary[0]["activities"][0]["load_basis"] == "heart_rate"
    total = rollups["windows"]["7"]["activities"]["total_training_load_hours"]
    expected = sum(d["activities"][0]["training_load_hours"] for d in summary)
    assert total == pytest.approx(expected, abs=1e-3)
    assert "Effort scoring: 7 activities by heart rate" in capsys.readouterr().out
