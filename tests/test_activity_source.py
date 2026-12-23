"""Intervals.icu is the preferred source of activities; Strava is optional."""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from trailtraining import activity_source as source
from trailtraining.pipelines import intervals
from trailtraining.util.errors import ConfigError, ExternalServiceError

TODAY = date(2026, 12, 21)


def _run(days_ago: int, minutes: float = 60, **extra: Any) -> dict[str, Any]:
    day = TODAY - timedelta(days=days_ago)
    return {
        "id": f"{days_ago}-{minutes}",
        "start_date_local": f"{day}T08:00:00",
        "sport_type": "Run",
        "moving_time": minutes * 60,
        "distance": 10_000,
        "average_heartrate": 150,
        **extra,
    }


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("TRAILTRAINING_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("INTERVALS_API_KEY", "k")
    monkeypatch.delenv(source.SETTING, raising=False)
    processing = tmp_path / "processing"
    processing.mkdir()
    (tmp_path / "prompting").mkdir()
    return processing


def _save(folder: Path, watch: list[dict[str, Any]], strava: list[dict[str, Any]]) -> None:
    (folder / source.INTERVALS_FILE).write_text(json.dumps({"activities": watch}))
    (folder / source.STRAVA_FILE).write_text(json.dumps(strava))


def test_a_new_person_needs_only_an_intervals_key(folder: Path) -> None:
    assert source.resolve(folder, today=TODAY).name == "intervals"


def test_without_a_key_strava_is_still_possible(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INTERVALS_API_KEY", "")
    assert source.resolve(folder, today=TODAY).name == "strava"


def test_switches_once_intervals_has_the_recent_sessions(folder: Path) -> None:
    strava = [_run(i) for i in range(1, 41)]
    # Slightly different moving times, as between the two services.
    _save(folder, [_run(i, 57) for i in range(1, 39)], strava)
    assert source.resolve(folder, today=TODAY).name == "intervals"
    _save(folder, [_run(i) for i in range(1, 11)], strava)
    kept = source.resolve(folder, today=TODAY)
    assert kept.name == "strava" and "10 of your 40" in kept.reason
    assert "Download old data" in source.describe(kept, folder)


def test_a_stale_strava_connection_doesnt_hold_back(folder: Path) -> None:
    """Strava stopped nine months ago (HTTP 403); the watch still syncs."""
    _save(folder, [_run(i) for i in range(1, 20)], [_run(i) for i in range(275, 400)])
    chosen = source.resolve(folder, today=TODAY)
    assert chosen.name == "intervals"
    assert "125 older sessions exist only on Strava" in source.describe(chosen, folder)


def test_two_sessions_on_one_day_arent_matched_twice() -> None:
    strava = [_run(1, 60), _run(1, 58), _run(2, 5)]  # the 5-minute one is ignored
    assert source.coverage([_run(1, 59)], strava, today=TODAY) == (1, 2)


def test_the_setting_wins_and_typos_are_explained(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save(folder, [_run(1)], [_run(1)])
    monkeypatch.setenv(source.SETTING, "Strava")
    assert source.resolve(folder, today=TODAY).name == "strava"
    monkeypatch.setenv(source.SETTING, "garmin")
    with pytest.raises(ConfigError, match="auto, intervals or strava"):
        source.resolve(folder, today=TODAY)


def test_combine_never_mixes_the_two(folder: Path) -> None:
    from trailtraining.data import combine

    _save(
        folder,
        [_run(1, name="Watch"), _run(2, name="Via Strava", source="STRAVA")],
        [_run(1, name="Strava copy"), _run(300, name="Old Strava")],
    )
    combine.main()
    prompting = folder.parent / "prompting"
    text = (prompting / "combined_summary.json").read_text()
    assert "Watch" in text and "Strava" not in text
    rollups = json.loads((prompting / "combined_rollups.json").read_text())
    assert rollups["activity_source"] == "intervals"


def test_ai_commands_warn_about_strava_data(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        source.warn_if_ai_gets_strava({"activity_source": "intervals"})
        assert not caplog.records
        source.warn_if_ai_gets_strava({})  # combined by an older version
    assert "Strava" in caplog.text


class _Reply:
    def __init__(self, status: int, data: Any) -> None:
        self.status_code, self._data, self.text = status, data, ""

    def json(self) -> Any:
        return self._data

    def raise_for_status(self) -> None: ...


def test_heart_rate_details_come_from_intervals_and_are_kept(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[str] = []

    def get(url: str, **_kw: Any) -> _Reply:
        asked.append(url)
        return _Reply(
            200,
            [
                {"type": "time", "data": [0, 10, 20]},
                {"type": "heartrate", "data": [150, 151, 172]},
            ],
        )

    monkeypatch.setattr(intervals._SESSION, "get", get)
    monkeypatch.setattr(intervals, "fetch_activities", lambda *_a: ([_run(1)], 3))
    intervals.save_activities(TODAY.isoformat())
    intervals.save_activities(TODAY.isoformat())
    assert len(asked) == 1 and asked[0].endswith("/activity/1-60/streams.json")
    saved, from_strava = source.load_intervals(folder)
    assert saved[0]["hr_histogram"] == {"150": 10, "170": 10} and from_strava == 3
    assert "3 more reached Intervals.icu through Strava" in capsys.readouterr().out


def test_failed_activities_only_matter_when_they_are_needed(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_a: Any) -> Any:
        raise ExternalServiceError("no")

    monkeypatch.setattr(intervals, "fetch_activities", fail)
    with pytest.raises(ExternalServiceError):
        intervals._save_activities_if_needed(TODAY.isoformat())
    monkeypatch.setenv(source.SETTING, "strava")
    intervals._save_activities_if_needed(TODAY.isoformat())


@pytest.mark.parametrize(
    ("found", "from_strava", "expected"),
    [([{}] * 5, 0, "It works: 5"), ([], 8, "through Strava"), ([], 0, "no activities yet")],
)
def test_setup_checks_the_key_straight_away(
    found: list[Any],
    from_strava: int,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from trailtraining.init_profile import check_intervals

    monkeypatch.setenv("INTERVALS_API_KEY", "")
    monkeypatch.setenv("INTERVALS_ATHLETE_ID", "")
    monkeypatch.setattr(intervals, "fetch_activities", lambda *_a: (found, from_strava))
    check_intervals({"INTERVALS_API_KEY": "secret-key"})
    out = capsys.readouterr().out
    assert expected in out and "secret-key" not in out


def test_today_says_when_no_activities_arrive(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trailtraining.commands import insight_commands
    from trailtraining.pipelines import run_all_intervals

    monkeypatch.setattr(run_all_intervals, "main", lambda: None)
    assert "Connect your watch" in (insight_commands._fetch_latest(False) or "")
    _save(folder, [_run(1)], [])
    assert insight_commands._fetch_latest(False) is None
