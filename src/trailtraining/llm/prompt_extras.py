"""Deterministic sections added to AI prompts: training status and fueling targets."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

STATUS_PROMPTS = {"training-plan", "recovery-status", "session-review", "meal-plan", "race-fueling"}
NUTRITION_PROMPTS = {"meal-plan", "race-fueling"}


def build_prompt_extras(
    prompt_name: str,
    combined: list[dict[str, Any]],
    prompting_dir: Path,
    *,
    goal: str,
    today: Optional[date] = None,
) -> list[str]:
    """Never fails the coach run: a problem here only drops the extra section."""
    from trailtraining.analysis.adherence import load_latest_plan
    from trailtraining.analysis.render import status_prompt_section
    from trailtraining.analysis.status import build_status_report
    from trailtraining.nutrition.targets import build_nutrition_targets, nutrition_prompt_section

    lines: list[str] = []
    if prompt_name not in STATUS_PROMPTS:
        return lines
    try:
        plan = load_latest_plan(prompting_dir)
        report = build_status_report(combined, today=today, plan=plan, goal=goal)
        lines += status_prompt_section(report)
        if prompt_name in NUTRITION_PROMPTS:
            targets = build_nutrition_targets(plan, combined, goal=goal, today=today)
            lines += nutrition_prompt_section(targets, status_flags=report.get("flags") or [])
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("Could not add training status to the prompt: %s", exc)
    return lines
