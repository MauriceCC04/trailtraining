"""Deterministic sections added to AI prompts: goal brief, training status, fueling targets."""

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
    goal: Any,
    today: Optional[date] = None,
    plan_days: int = 7,
) -> list[str]:
    """Never fails the coach run: a problem here only drops the extra section."""
    from trailtraining.analysis.adherence import load_latest_plan
    from trailtraining.analysis.render import status_prompt_section
    from trailtraining.analysis.status import build_status_report
    from trailtraining.goal import goals_for
    from trailtraining.llm.goal_brief import goal_brief_lines
    from trailtraining.nutrition.targets import build_nutrition_targets, nutrition_prompt_section

    lines: list[str] = []
    if prompt_name not in STATUS_PROMPTS:
        return lines
    goals = goals_for(goal, today=today)
    try:
        lines += goal_brief_lines(goals, combined=combined, today=today, plan_days=plan_days)
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("Could not add the goal brief to the prompt: %s", exc)
    goal = goals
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
