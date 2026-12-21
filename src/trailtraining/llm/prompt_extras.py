"""Deterministic sections added to AI prompts: goal brief, training status, fueling targets."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

STATUS_PROMPTS = {"training-plan", "recovery-status", "session-review", "meal-plan", "race-fueling"}
NUTRITION_PROMPTS = {"meal-plan", "race-fueling"}


def current_plan_lines(
    plan: Optional[dict[str, Any]], *, today: Optional[date] = None
) -> list[str]:
    """The saved plan's coming days, so reports talk about the real sessions."""
    start = (today or date.today()).isoformat()
    days = [
        d
        for d in ((plan or {}).get("plan") or {}).get("days") or []
        if isinstance(d, dict) and str(d.get("date"))[:10] >= start
    ]
    if not days:
        return []
    lines = ["## Current training plan (fixed: refer to it, don't rewrite it)"]
    for d in days:
        if d.get("is_rest_day"):
            lines.append(f"- {str(d.get('date'))[:10]}: rest")
            continue
        lines.append(
            f"- {str(d.get('date'))[:10]}: {d.get('title') or d.get('session_type')}, "
            f"{d.get('duration_minutes')} min; {d.get('terrain') or ''}".rstrip("; ")
        )
    lines.append("")
    return lines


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
    if prompt_name != "training-plan":
        lines += current_plan_lines(load_latest_plan(prompting_dir), today=today)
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
