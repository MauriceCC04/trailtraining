# src/trailtraining/llm/presets.py

from __future__ import annotations

from trailtraining import sports
from trailtraining.llm import prompts as base_prompts


def _norm_style(style: str) -> str:
    """Old style names and sport profile ids -> a sport profile id."""
    return sports.normalize_profile_id(style, default="generic")


def sport_notes(style: str) -> str:
    """The per-sport section appended to the coach instructions (from trailtraining.sports)."""
    p = sports.get_profile(style)
    lines = [f"SPORT NOTES - {p.name}"]
    if p.id == "generic":
        lines.append("- No single sport: follow the goal brief for the athlete's sports.")
    else:
        lines.append(f"- The athlete is training as a {p.athlete_word}.")
    lines.append(f"- Key sessions: {'; '.join(p.key_sessions)}.")
    lines.append(f"- Intensity measures: {', '.join(p.intensity_measures)}.")
    lines.append(f"- What events in this sport demand: {', '.join(p.demands)}.")
    lines.extend(f"- {note}" for note in p.planning_notes)
    lines.append(f"- Settings to name in sessions: {p.terrain_examples}.")
    lines.append(
        f"- A single long session in this sport usually tops out around {p.long_session_cap_h:g} h."
    )
    return "\n".join(lines)


def get_system_prompt(style: str) -> str:
    return base_prompts.SYSTEM_PROMPT.rstrip() + "\n\n" + sport_notes(style) + "\n"


_WORKOUT_QUALITY = """
Per-session workout quality — EVERY training day MUST include ALL of these in the `workout` field:
- Warm-up: specific duration (e.g. "10 min easy jog", "15 min easy spin", "400 m easy swim + drills") + purpose
- Main set: specific structure in the session's sport (e.g. "4x8 min at tempo effort with 3 min easy between", "3x12 min sweet-spot with 5 min easy spin", "10x100 m at threshold pace, 15 s rest")
- Cool-down: specific duration (e.g. "10 min easy + stretching")
- Target RPE or HR zone (e.g. "RPE 4-5/10", "Zone 2 HR"; power or pace only if known)
- Setting/equipment note when relevant (e.g. "trails with 100-150 m climbing", "flat road", "indoor trainer", "50 m pool")
Do NOT write one-liner session descriptions. Generic phrases like "Easy session to maintain aerobic fitness" are NOT acceptable.
"""


def _multiweek_addendum(plan_days: int) -> str:
    weeks = plan_days // 7
    remainder = plan_days % 7
    week_desc = f"{weeks} weeks" + (f" + {remainder} days" if remainder else "")
    return f"""
Multi-week plan structure ({plan_days} days / {week_desc}):
- Plan ALL {plan_days} days in plan.days — every day needs a date, session_type, duration, etc.
- If a "Training pattern" section is present, follow its weekly targets instead of the list below.
- Otherwise structure the {weeks} weeks with progressive periodization:
  - Week 1: Establish the baseline; volume at or slightly below recent 7-day load (ramp constraint applies to week 1 only).
  - Weeks 2-{max(2, weeks - 1)}: Progressive loading; increase volume ~5-10 % per week or alternate build / consolidate.
  - Week {weeks}: Recovery/consolidation; reduce volume ~20-30 %, add extra easy/rest days.
- Apply hard-day and rest-day constraints PER rolling 7-day window throughout all weeks:
  - ≤2 consecutive hard days, ≤3 hard days per 7-day window, ≥1 rest per 7-day window.
- weekly_totals in the output MUST reflect WEEK 1 values only (not the full-period or average total).
- If a race date is given in the Race Goal Context, calibrate phases accordingly (taper in the final week if ≤2 weeks to race).
"""


def get_task_prompt(prompt_name: str, style: str, plan_days: int = 7) -> str:
    """The text for the prompt's '## Task' section.

    The training-plan task is the same for every sport; the sport-specific parts come
    from the goal brief and the sport notes in the instructions.
    """
    if prompt_name == "training-plan":
        base = base_prompts.PROMPTS["training-plan"]
        if plan_days != 7:
            base = base.replace("7-day", f"{plan_days}-day")
            base = base.replace("7-Day", f"{plan_days}-Day")
            base += _multiweek_addendum(plan_days)
        return base + _WORKOUT_QUALITY

    p: dict[str, str] = base_prompts.PROMPTS
    if prompt_name in p:
        return p[prompt_name]

    raise KeyError(f"Unknown prompt_name: {prompt_name}")
