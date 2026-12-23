"""The training data the chat may use.

Strava's API policy (section 5.3) doesn't allow data from its API, or anything derived
from it, to be given to an AI model. So the chat never opens combined_summary.json,
which mixes in Strava. It builds its own view from the watch data in Intervals.icu and
recalculates load, readiness and trends from that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional

from trailtraining.util.state import load_json

HOW_TO_ADD_ACTIVITIES = (
    "The chat has no activities it may use. Strava doesn't allow its data to be given to an AI, "
    "so connect your watch (COROS, Garmin, Polar, Suunto...) directly to Intervals.icu under "
    "Settings > Connections, then update your data."
)


@dataclass
class TrainingView:
    today: date
    combined: list[dict[str, Any]] = field(default_factory=list)
    plan: Optional[dict[str, Any]] = None
    from_strava: int = 0

    @property
    def activities(self) -> list[dict[str, Any]]:
        return [a for day in self.combined for a in day["activities"]]

    @property
    def activity_range(self) -> Optional[tuple[str, str]]:
        days = [d["date"] for d in self.combined if d["activities"]]
        return (days[0], days[-1]) if days else None

    def notice(self) -> str:
        """One sentence for the person about what's missing, or ""."""
        if not self.activities:
            return HOW_TO_ADD_ACTIVITIES
        if self.from_strava:
            return (
                f"{self.from_strava} activities reached Intervals.icu through Strava, so the chat "
                "can't use them. Totals may be lower than in your reports."
            )
        return ""


def load_view(processing_dir: Path, prompting_dir: Path, *, today: date) -> TrainingView:
    from trailtraining.analysis.adherence import load_latest_plan
    from trailtraining.analysis.labels import annotate_labels
    from trailtraining.data.combine import (
        _goal_families,
        _load_activities_by_date,
        _load_sleep_by_date,
    )
    from trailtraining.metrics.effort import annotate_combined
    from trailtraining.pipelines.intervals import ACTIVITIES_FILE, _is_strava

    path = processing_dir / ACTIVITIES_FILE
    raw = load_json(path, default=None)
    raw = raw if isinstance(raw, dict) else {}
    by_day = _load_activities_by_date(str(path), raw.get("activities") or [])
    by_day = {d: [a for a in acts if not _is_strava(a)] for d, acts in by_day.items()}
    sleep = _load_sleep_by_date(str(processing_dir / "filtered_sleep.json"))
    combined = [
        {"date": d, "sleep": sleep.get(d), "activities": by_day.get(d, [])}
        for d in sorted(set(sleep) | set(by_day))
    ]
    annotate_combined(combined)
    annotate_labels(combined, _goal_families())
    return TrainingView(
        today=today,
        combined=combined,
        plan=load_latest_plan(prompting_dir),
        from_strava=int(raw.get("from_strava") or 0),
    )
