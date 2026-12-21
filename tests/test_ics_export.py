from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from trailtraining.contracts import TrainingPlanArtifact
from trailtraining.ics_export import export_plan_to_ics, find_latest_plan, plan_to_ics
from trailtraining.util.errors import ConfigError, MissingArtifactError

from tests._artifact_builders import make_training_plan_artifact


def _artifact() -> TrainingPlanArtifact:
    return TrainingPlanArtifact.model_validate(make_training_plan_artifact())


def _unfold(ics: str) -> str:
    return ics.replace("\r\n ", "")


def _uids(ics: str) -> list[str]:
    return [line for line in _unfold(ics).split("\r\n") if line.startswith("UID:")]


def test_description_uses_real_line_breaks_not_literal_backslash_n() -> None:
    ics = _unfold(plan_to_ics(_artifact()))
    descriptions = [line for line in ics.split("\r\n") if line.startswith("DESCRIPTION:")]

    assert any("\\nPurpose:" in d for d in descriptions)
    # A double-escaped backslash would show up as literal "\n" text in calendar apps.
    assert not any("\\\\n" in d for d in descriptions)


def test_uids_are_stable_across_exports_and_scoped_by_profile() -> None:
    a = plan_to_ics(_artifact(), uid_namespace="alice")
    b = plan_to_ics(_artifact(), uid_namespace="alice")
    c = plan_to_ics(_artifact(), uid_namespace="bob")

    assert _uids(a) == _uids(b)
    assert len(set(_uids(a))) == len(_uids(a))
    assert _uids(a) != _uids(c)
    assert all("-alice-" in uid for uid in _uids(a))


def test_events_carry_a_sequence_number() -> None:
    ics = plan_to_ics(_artifact())
    events = ics.count("BEGIN:VEVENT")
    assert ics.count("\r\nSEQUENCE:") == events


def test_unknown_timezone_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="Unknown timezone"):
        plan_to_ics(_artifact(), timezone_id="Mars/Olympus_Mons")


def test_start_hour_out_of_range_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="between 0 and 23"):
        plan_to_ics(_artifact(), start_hour=25)


def _write(path: Path, mtime: float) -> None:
    path.write_text(json.dumps(make_training_plan_artifact()), encoding="utf-8")
    os.utime(path, (mtime, mtime))


def test_find_latest_plan_prefers_selected_plan_from_same_revise_run(tmp_path: Path) -> None:
    _write(tmp_path / "coach_brief_training-plan.json", 1_000)
    _write(tmp_path / "revised-plan.json", 2_000)
    _write(tmp_path / "selected-plan.json", 2_000.5)

    assert find_latest_plan(str(tmp_path)).name == "selected-plan.json"

    # Even if the timestamps land in the opposite order, the same run still picks selected.
    os.utime(tmp_path / "revised-plan.json", (2_001, 2_001))
    assert find_latest_plan(str(tmp_path)).name == "selected-plan.json"


def test_find_latest_plan_uses_newer_coach_plan(tmp_path: Path) -> None:
    _write(tmp_path / "revised-plan.json", 2_000)
    _write(tmp_path / "selected-plan.json", 2_000)
    _write(tmp_path / "coach_brief_training-plan.json", 3_000)

    assert find_latest_plan(str(tmp_path)).name == "coach_brief_training-plan.json"


def test_find_latest_plan_ignores_stale_selected_plan(tmp_path: Path) -> None:
    _write(tmp_path / "selected-plan.json", 1_000)
    _write(tmp_path / "revised-plan.json", 2_000)

    assert find_latest_plan(str(tmp_path)).name == "revised-plan.json"


def test_missing_plan_raises_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(MissingArtifactError) as exc:
        export_plan_to_ics(str(tmp_path))
    assert exc.value.hint and "coach" in exc.value.hint


def test_cli_rejects_bad_start_hour() -> None:
    from trailtraining.commands.parser import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["plan-to-ics", "--start-hour", "25"])
