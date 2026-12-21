from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from trailtraining import sports

# Kept for older callers; new code uses trailtraining.goal.default_goal_line.
DEFAULT_PRIMARY_GOAL_BY_STYLE = {
    "trailrunning": "to become a faster trail runner",
    "trail": "to become a faster trail runner",
    "triathlon": "to become a faster triathlete",
}

DEFAULT_PRIMARY_GOAL = "to become a fitter, healthier endurance athlete"


def default_primary_goal_for_style(style: str | None) -> str:
    s = (style or "").strip().lower()
    if s in DEFAULT_PRIMARY_GOAL_BY_STYLE:
        return DEFAULT_PRIMARY_GOAL_BY_STYLE[s]
    from trailtraining.goal import default_goal_line

    return default_goal_line(sports.normalize_profile_id(s))


@dataclass(frozen=True)
class MarkerDefinition:
    marker_id: str
    label: str
    description: str
    failure_condition: str = ""  # crisp condition under which this marker scores 1 or fails


@dataclass(frozen=True)
class RubricDefinition:
    rubric_id: str
    label: str
    weight: int
    description: str
    markers: tuple[MarkerDefinition, ...]


_BASE_RUBRIC_META: tuple[dict[str, Any], ...] = (
    {
        "rubric_id": "goal_alignment",
        "label": "Goal alignment",
        "weight": 30,
        "description": (
            "The plan should clearly support the athlete's stated goal rather than drifting into "
            "generic wellness advice or irrelevant training."
        ),
    },
    {
        "rubric_id": "plan_coherence",
        "label": "Plan coherence",
        "weight": 25,
        "description": (
            "The week should hang together logically: hard/easy spacing, sensible duration mix, "
            "and day-level purposes that match the claimed weekly totals."
        ),
    },
    {
        "rubric_id": "explanation_quality",
        "label": "Explanation quality",
        "weight": 20,
        "description": (
            "Reasoning and explanations should be useful, specific, and clearly tied to the plan "
            "and context, not vague template language."
        ),
    },
    {
        "rubric_id": "caution_proportionality",
        "label": "Caution proportionality",
        "weight": 15,
        "description": (
            "Cautions and reasoning should feel proportionate to readiness, overreach risk, and "
            "data quality. Neither reckless nor excessively defensive."
        ),
    },
    {
        "rubric_id": "actionability",
        "label": "Actionability",
        "weight": 10,
        "description": (
            "A real athlete should be able to follow the week without guessing what sessions mean "
            "or how to execute them."
        ),
    },
)


def _m(marker_id: str, label: str, description: str, failure: str = "") -> MarkerDefinition:
    return MarkerDefinition(marker_id, label, description, failure)


_MULTISPORT_PROFILES = {"triathlon", "multisport"}


def _markers_for(
    profile: sports.SportProfile, primary_goal: str
) -> dict[str, tuple[MarkerDefinition, ...]]:
    """Markers for one sport profile. Marker ids are stable; descriptions follow the goal."""
    goal = primary_goal.strip() or "the athlete's stated goal"
    multi = profile.id in _MULTISPORT_PROFILES
    specific = tuple(_m(mid, label, desc) for mid, label, desc in profile.specificity_markers)
    cross_rule = profile.cross_training_rule or (
        "Several sessions outside the goal's sports without a stated reason connecting them to "
        "the goal."
    )
    goal_alignment = (
        _m(
            "goal_specificity",
            "Goal specificity",
            f"The plan clearly targets the athlete's goal ({goal}) and the event's demands "
            f"({', '.join(profile.demands)}), not a template for another sport or distance.",
        ),
        *specific,
        _m(
            "progression_fit",
            "Progression fit",
            "The week moves the athlete forward for the goal's phase without obvious mismatch.",
        ),
        _m(
            "non_competing_focus",
            "Non-competing focus",
            "Extra sessions support the main goal rather than distracting from it.",
            cross_rule,
        ),
    )
    plan_coherence = [
        _m(
            "hard_easy_spacing",
            "Hard/easy spacing",
            "Hard sessions are spaced sensibly with recovery around them"
            + (" across disciplines." if multi else "."),
        ),
        _m(
            "weekly_totals_arithmetic",
            "Weekly totals arithmetic",
            "The sum of individual session durations matches the stated weekly_totals "
            "planned_moving_time_hours within a reasonable tolerance.",
        ),
        _m(
            "session_type_purpose_alignment",
            "Session type/purpose alignment",
            "Each session's sport, type and workout description match the stated purpose for "
            "that day — e.g. a session labelled 'easy' should not have an interval workout.",
        ),
        _m(
            "workout_purpose_fit",
            "Workout-purpose fit",
            "Each workout description matches the stated purpose.",
        ),
        _m(
            "load_progression_logic",
            "Load progression logic",
            "The load and emphasis across the week feel plausible and coherent.",
            "Planned week 1 volume is more than 15% above both the last 7 days and the athlete's "
            "typical hard week (see Training pattern / effective_constraints) without explicit "
            "justification in the plan narrative.",
        ),
    ]
    if multi:
        plan_coherence.append(
            _m(
                "discipline_distribution",
                "Discipline distribution",
                "Stress from each discipline is distributed in a coherent way across the week.",
            )
        )
    plan_coherence.append(
        _m(
            "week_coherence",
            "Week coherence (score last)",
            "Given all individual sessions, does the week make sense as a unit — not just "
            "per-session, but in terms of how fatigue accumulates and whether the hard/easy "
            "pattern holds up end-to-end" + (" across all disciplines." if multi else "."),
        )
    )
    explanation = [
        _m(
            "specificity",
            "Specificity",
            "The explanation uses specific plan details and context, not boilerplate.",
        ),
        _m(
            "actionable_reasoning",
            "Actionable reasoning",
            "The athlete can understand why the plan is structured this way.",
        ),
        _m(
            "non_generic_language",
            "Non-generic language",
            "The language avoids bland motivational filler and generic advice.",
        ),
        _m(
            "useful_day_purposes",
            "Useful day purposes",
            "Day-level purposes explain what each session is doing for the athlete.",
        ),
    ]
    if multi:
        explanation.insert(
            1,
            _m(
                "discipline_reasoning",
                "Discipline reasoning",
                "The plan explains why each discipline's work is included and how they fit together.",
            ),
        )
    caution = [
        _m(
            "risk_context_match",
            "Risk-context match",
            "Warnings match the actual context instead of overreacting or underreacting.",
        ),
        _m(
            "missing_data_acknowledgment",
            "Missing data acknowledgment",
            "The plan explicitly acknowledges when recovery signals (sleep, HRV, RHR) "
            "are missing or sparse rather than silently omitting them.",
        ),
        _m(
            "missing_data_behavioral_response",
            "Missing data behavioral response",
            "When data is missing, the plan adjusts its prescriptions conservatively "
            "rather than proceeding as if full telemetry were present.",
        ),
        _m(
            "caution_tone",
            "Caution tone",
            "The tone is calm and proportionate rather than alarmist or dismissive.",
        ),
    ]
    if multi:
        caution.insert(
            1,
            _m(
                "cross_discipline_load_awareness",
                "Cross-discipline load awareness",
                "Cautions reflect total stress across all disciplines rather than only one.",
            ),
        )
    actionability = (
        _m(
            "session_clarity",
            "Session clarity",
            "Sessions are concrete enough to execute in their sport.",
        ),
        _m("followability", "Followability", "The week is practical to follow from day to day."),
        _m(
            "recovery_integration",
            "Recovery integration",
            "Recovery actions are useful and connected to the week.",
        ),
        _m(
            "time_budget_fit",
            "Time budget fit",
            "The week fits the athlete's stated time budget and training days when the goal gives "
            "them (score 5 when none is given).",
        ),
    )
    return {
        "goal_alignment": goal_alignment,
        "plan_coherence": tuple(plan_coherence),
        "explanation_quality": tuple(explanation),
        "caution_proportionality": tuple(caution),
        "actionability": actionability,
    }


def _normalize_style(style: str | None) -> str:
    """Style names, sport profile ids and old presets -> a sport profile id."""
    return sports.normalize_profile_id(style, default="generic")


def _build_rubrics_for_style(
    style: str | None, primary_goal: str | None = None
) -> tuple[RubricDefinition, ...]:
    profile = sports.get_profile(_normalize_style(style))
    style_markers = _markers_for(profile, primary_goal or "")
    rubrics: list[RubricDefinition] = []
    for meta in _BASE_RUBRIC_META:
        rubrics.append(
            RubricDefinition(
                rubric_id=str(meta["rubric_id"]),
                label=str(meta["label"]),
                weight=int(meta["weight"]),
                description=str(meta["description"]),
                markers=style_markers[str(meta["rubric_id"])],
            )
        )
    return tuple(rubrics)


DEFAULT_RUBRICS: tuple[RubricDefinition, ...] = _build_rubrics_for_style("generic")


def get_default_rubrics(
    style: str | None = None, primary_goal: str | None = None
) -> tuple[RubricDefinition, ...]:
    return _build_rubrics_for_style(style, primary_goal)


def rubric_map(
    rubrics: Iterable[RubricDefinition] | None = None,
    *,
    style: str | None = None,
) -> dict[str, RubricDefinition]:
    rr = tuple(rubrics or get_default_rubrics(style))
    return {rubric.rubric_id: rubric for rubric in rr}


def marker_map(
    rubrics: Iterable[RubricDefinition] | None = None,
    *,
    style: str | None = None,
) -> dict[str, MarkerDefinition]:
    out: dict[str, MarkerDefinition] = {}
    for rubric in tuple(rubrics or get_default_rubrics(style)):
        for marker in rubric.markers:
            out[marker.marker_id] = marker
    return out


def _header(resolved_style: str, resolved_goal: str) -> list[str]:
    profile = sports.get_profile(resolved_style)
    return [
        f"Style: {resolved_style} ({profile.name})",
        f"Primary goal: {resolved_goal}",
        f"Goal sports: {', '.join(profile.families) or 'as stated in the goal'}",
        f"What the goal demands: {', '.join(profile.demands)}",
    ]


def _render_rubric_lines(rubric: RubricDefinition) -> list[str]:
    lines = [f"- {rubric.rubric_id} ({rubric.weight}%): {rubric.description}"]
    for marker in rubric.markers:
        marker_line = f"  - {marker.marker_id}: {marker.description}"
        if marker.failure_condition:
            marker_line += f" [FAIL if: {marker.failure_condition}]"
        lines.append(marker_line)
    lines.append("")
    return lines


def render_rubrics_for_prompt(
    rubrics: Iterable[RubricDefinition] | None = None,
    *,
    style: str | None = None,
    primary_goal: str | None = None,
) -> str:
    resolved_style = _normalize_style(style)
    resolved_goal = str(primary_goal or "").strip() or default_primary_goal_for_style(style)
    rr = tuple(rubrics or get_default_rubrics(resolved_style, resolved_goal))
    lines = [
        *_header(resolved_style, resolved_goal),
        "Score each rubric from 0 to 100.",
        "Score each marker from 0 to 5.",
        "Use pass / partial / fail for each marker.",
        "Reason from the provided plan and context only.",
        "",
    ]
    for rubric in rr:
        lines += _render_rubric_lines(rubric)
    return "\n".join(lines).strip()


def render_rubric_batch_for_prompt(
    rubric_ids: list[str],
    *,
    style: str | None = None,
    primary_goal: str | None = None,
) -> str:
    """Render only the rubrics in rubric_ids for use in a per-batch prompt."""
    resolved_style = _normalize_style(style)
    resolved_goal = str(primary_goal or "").strip() or default_primary_goal_for_style(style)
    all_rubrics = {r.rubric_id: r for r in get_default_rubrics(resolved_style, resolved_goal)}
    lines = [
        *_header(resolved_style, resolved_goal),
        "Score each rubric from 0 to 100.",
        "Score each marker from 0 to 5.",
        "Use pass / partial / fail for each marker.",
        "For each marker: write observation first (what you see), then score.",
        "Reason from the provided plan and context only.",
        "",
    ]
    for rubric_id in rubric_ids:
        rubric = all_rubrics.get(rubric_id)
        if rubric:
            lines += _render_rubric_lines(rubric)
    return "\n".join(lines).strip()


def weighted_score_from_rubric_scores(
    rubric_scores: dict[str, Any],
    rubrics: Iterable[RubricDefinition] | None = None,
    *,
    style: str | None = None,
) -> float:
    rr = tuple(rubrics or get_default_rubrics(style))
    total_weight = sum(r.weight for r in rr) or 1
    weighted_total = 0.0
    for rubric in rr:
        raw = rubric_scores.get(rubric.rubric_id, 0)
        if isinstance(raw, dict):
            raw = raw.get("score", 0)
        try:
            score = float(raw)
        except (TypeError, ValueError):
            score = 0.0
        score = max(0.0, min(100.0, score))
        weighted_total += score * rubric.weight
    return round(weighted_total / total_weight, 1)


def grade_from_score(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"
