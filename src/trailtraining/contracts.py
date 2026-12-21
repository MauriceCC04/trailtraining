from __future__ import annotations

import datetime as dt
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SnapshotStats(StrictModel):
    distance_km: str
    moving_time_hours: str
    elevation_m: str
    activity_count: str
    sleep_hours_mean: str
    hrv_mean: str
    rhr_mean: str

    @field_validator(
        "distance_km",
        "moving_time_hours",
        "elevation_m",
        "activity_count",
        "sleep_hours_mean",
        "hrv_mean",
        "rhr_mean",
        mode="before",
    )
    @classmethod
    def _coerce_to_str(cls, v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, (int, float)):
            return str(v)
        return str(v)


class TrainingMeta(StrictModel):
    today: dt.date
    plan_start: dt.date
    plan_days: int = Field(ge=1, le=28)
    style: str
    primary_goal: str = "to become a faster endurance athlete"
    lifestyle_notes: str = ""

    @field_validator("today", "plan_start", mode="before")
    @classmethod
    def _parse_date(cls, v: Any) -> dt.date:
        if isinstance(v, dt.date):
            return v
        if isinstance(v, str):
            return dt.date.fromisoformat(v[:10])
        raise ValueError(f"Cannot parse date from {v!r}")


class WeeklyTotals(StrictModel):
    planned_distance_km: Optional[float] = Field(default=None, ge=0)
    planned_moving_time_hours: float = Field(ge=0)
    planned_elevation_m: Optional[float] = Field(default=None, ge=0)


class Recovery(StrictModel):
    actions: list[str] = Field(default_factory=list)
    signal_ids: list[str] = Field(default_factory=list)


class RiskItem(StrictModel):
    severity: Literal["low", "medium", "high"]
    message: str
    signal_ids: list[str] = Field(default_factory=list)


class Citation(StrictModel):
    citation_id: str = ""
    signal_id: str
    source: str
    date_range: str
    value: str

    @model_validator(mode="after")
    def _default_citation_id(self) -> Citation:
        if not self.citation_id:
            safe_signal = (self.signal_id or "unknown").strip().replace(" ", "_")
            self.citation_id = f"cit_{safe_signal}"
        return self


class ClaimAttribution(StrictModel):
    claim_id: str
    field_path: str
    claim_text: str
    signal_ids: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    support_level: Literal["supported", "weak", "unsupported"]


class Snapshot(StrictModel):
    last7: SnapshotStats
    baseline28: SnapshotStats
    notes: str


class EffectiveConstraintsArtifact(StrictModel):
    allowed_week1_hours: Optional[float] = None
    effective_max_ramp_pct: float
    effective_max_hard_per_7d: int
    effective_max_consecutive_hard: int
    min_rest_per_7d: int
    readiness_status: Optional[str] = None
    overreach_risk_level: Optional[str] = None
    recovery_capability_key: Optional[str] = None
    lifestyle_notes: str = ""
    reasons: list[str] = Field(default_factory=list)
    allowed_basis: str = ""


class Readiness(StrictModel):
    status: Literal["primed", "steady", "fatigued"]
    rationale: str
    signal_ids: list[str] = Field(default_factory=list)


_HARD_SESSION_TYPES = {"tempo", "intervals", "hills"}


class PlanDay(StrictModel):
    date: dt.date
    title: str
    session_type: Literal[
        "rest",
        "easy",
        "aerobic",
        "long",
        "tempo",
        "intervals",
        "hills",
        "skills",
        "strength",
        "cross",
    ]
    sport: str = ""
    is_rest_day: bool
    is_hard_day: bool
    duration_minutes: int = Field(ge=0, le=420)
    target_intensity: str
    terrain: str
    workout: str
    purpose: str
    signal_ids: list[str] = Field(default_factory=list)
    estimated_distance_km: Optional[float] = Field(default=None, ge=0)
    estimated_elevation_m: Optional[float] = Field(default=None, ge=0)

    @field_validator("date", mode="before")
    @classmethod
    def _parse_date(cls, v: Any) -> dt.date:
        if isinstance(v, dt.date):
            return v
        if isinstance(v, str):
            return dt.date.fromisoformat(v[:10])
        raise ValueError(f"Cannot parse date from {v!r}")

    @model_validator(mode="after")
    def _validate_internal_consistency(self) -> PlanDay:
        if self.is_rest_day or self.session_type == "rest":
            if not self.is_rest_day or self.session_type != "rest":
                raise ValueError(
                    "Rest days must set both is_rest_day=true and session_type='rest'."
                )
            if self.is_hard_day:
                raise ValueError("Rest days cannot be marked hard.")
            if self.duration_minutes != 0:
                raise ValueError("Rest days must have duration_minutes == 0.")
        else:
            if self.session_type in _HARD_SESSION_TYPES and not self.is_hard_day:
                raise ValueError("High-intensity session_types must be marked hard.")
            if self.session_type not in _HARD_SESSION_TYPES and self.is_hard_day:
                raise ValueError(
                    "Only high-intensity session_types (tempo/intervals/hills) may be marked hard."
                )
        return self


class Plan(StrictModel):
    weekly_totals: WeeklyTotals
    days: list[PlanDay] = Field(min_length=1, max_length=28)


class TrainingPlanArtifact(StrictModel):
    meta: TrainingMeta
    snapshot: Snapshot
    readiness: Readiness
    plan: Plan
    recovery: Recovery
    risks: list[RiskItem] = Field(default_factory=list)
    data_notes: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    claim_attributions: list[ClaimAttribution] = Field(default_factory=list)
    effective_constraints: Optional[EffectiveConstraintsArtifact] = None


class MachineReadiness(StrictModel):
    status: Literal["primed", "steady", "fatigued"]


class MachinePlanDay(StrictModel):
    date: dt.date
    session_type: Literal[
        "rest",
        "easy",
        "aerobic",
        "long",
        "tempo",
        "intervals",
        "hills",
        "skills",
        "strength",
        "cross",
    ]
    sport: str = ""
    is_rest_day: bool
    is_hard_day: bool
    duration_minutes: int = Field(ge=0, le=420)
    target_intensity: str
    terrain: str
    workout: str
    estimated_distance_km: Optional[float] = Field(default=None, ge=0)
    estimated_elevation_m: Optional[float] = Field(default=None, ge=0)

    @field_validator("date", mode="before")
    @classmethod
    def _parse_date(cls, v: Any) -> dt.date:
        if isinstance(v, dt.date):
            return v
        if isinstance(v, str):
            return dt.date.fromisoformat(v[:10])
        raise ValueError(f"Cannot parse date from {v!r}")

    @model_validator(mode="after")
    def _validate_internal_consistency(self) -> MachinePlanDay:
        if self.is_rest_day or self.session_type == "rest":
            if not self.is_rest_day or self.session_type != "rest":
                raise ValueError(
                    "Rest days must set both is_rest_day=true and session_type='rest'."
                )
            if self.is_hard_day:
                raise ValueError("Rest days cannot be marked hard.")
            if self.duration_minutes != 0:
                raise ValueError("Rest days must have duration_minutes == 0.")
        else:
            if self.session_type in _HARD_SESSION_TYPES and not self.is_hard_day:
                raise ValueError("High-intensity session_types must be marked hard.")
            if self.session_type not in _HARD_SESSION_TYPES and self.is_hard_day:
                raise ValueError(
                    "Only high-intensity session_types (tempo/intervals/hills) may be marked hard."
                )
        return self


class MachinePlan(StrictModel):
    weekly_totals: WeeklyTotals
    days: list[MachinePlanDay] = Field(min_length=1, max_length=28)


class MachinePlanArtifact(StrictModel):
    meta: TrainingMeta
    readiness: MachineReadiness
    plan: MachinePlan


class PlanExplanationDay(StrictModel):
    date: dt.date
    title: str
    purpose: str
    signal_ids: list[str] = Field(default_factory=list)

    @field_validator("date", mode="before")
    @classmethod
    def _parse_date(cls, v: Any) -> dt.date:
        if isinstance(v, dt.date):
            return v
        if isinstance(v, str):
            return dt.date.fromisoformat(v[:10])
        raise ValueError(f"Cannot parse date from {v!r}")


class PlanExplanationArtifact(StrictModel):
    snapshot: Snapshot
    readiness_rationale: str
    readiness_signal_ids: list[str] = Field(default_factory=list)
    day_explanations: list[PlanExplanationDay] = Field(default_factory=list)
    recovery: Recovery
    risks: list[RiskItem] = Field(default_factory=list)
    data_notes: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    claim_attributions: list[ClaimAttribution] = Field(default_factory=list)


class Violation(StrictModel):
    code: str
    severity: Literal["low", "medium", "high"]
    category: str
    penalty: int
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class RubricScoreArtifact(StrictModel):
    score: Union[int, float]
    reasoning: str


class MarkerAssessmentArtifact(StrictModel):
    rubric: str
    marker_id: str
    marker: str
    verdict: Literal["pass", "partial", "fail"]
    score: Union[int, float]
    observation: Optional[str] = None
    evidence: str
    improvement_hint: str


class SoftAssessmentArtifact(StrictModel):
    model: str
    style: Optional[str] = None
    primary_goal: str
    summary: str
    overall_score: Union[int, float]
    grade: str
    confidence: Literal["low", "medium", "high"]
    rubric_scores: dict[str, RubricScoreArtifact] = Field(default_factory=dict)
    marker_results: list[MarkerAssessmentArtifact] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    suggested_improvements: list[str] = Field(default_factory=list)
    repaired: bool = False
    derived_fields: list[str] = Field(default_factory=list)
    inter_rater_runs: Optional[int] = None
    inter_rater_variance: Optional[dict[str, float]] = None


class EvaluationReportArtifact(StrictModel):
    score: Union[int, float]
    grade: str
    subscores: dict[str, Union[int, float]] = Field(default_factory=dict)
    stats: dict[str, Any] = Field(default_factory=dict)
    violations: list[Violation] = Field(default_factory=list)
    soft_assessment: Optional[SoftAssessmentArtifact] = None
    deterministic_score: Optional[Union[int, float]] = None
    deterministic_grade: Optional[str] = None
    score_components: dict[str, Union[int, float]] = Field(default_factory=dict)
    blocking_issues: list[str] = Field(default_factory=list)


class ForecastInputs(StrictModel):
    as_of_date: dt.date

    rhr_7d_mean_bpm: Optional[float] = None
    rhr_28d_mean_bpm: Optional[float] = None
    rhr_28d_std_bpm: Optional[float] = None
    rhr_delta_bpm: Optional[float] = None
    rhr_z: Optional[float] = None

    training_load_7d_hours: Optional[float] = None
    training_load_rolling7_mean_hours: Optional[float] = None
    training_load_rolling7_std_hours: Optional[float] = None
    training_load_delta_hours: Optional[float] = None
    training_load_z: Optional[float] = None

    atl_load_hours: Optional[float] = None
    ctl_load_hours: Optional[float] = None
    tsb_load_hours: Optional[float] = None

    sleep_7d_mean_hours: Optional[float] = None
    sleep_28d_mean_hours: Optional[float] = None
    sleep_28d_std_hours: Optional[float] = None
    sleep_delta_hours: Optional[float] = None
    sleep_z: Optional[float] = None

    hrv_7d_mean_ms: Optional[float] = None
    hrv_28d_mean_ms: Optional[float] = None
    hrv_28d_std_ms: Optional[float] = None
    hrv_delta_ms: Optional[float] = None
    hrv_z: Optional[float] = None

    recovery_capability_key: str = "load_only"
    recovery_capability_label: str = "I only have training data"

    sleep_days_7d: int = 0
    resting_hr_days_7d: int = 0
    hrv_days_7d: int = 0

    # Mean self-rated strain over the last 3 days: 0 = best, 1/3 = average, 1 = worst.
    subjective_strain_3d: Optional[float] = None
    subjective_days_3d: int = 0

    notes: list[str] = Field(default_factory=list)

    @field_validator("as_of_date", mode="before")
    @classmethod
    def _parse_date(cls, v: Any) -> dt.date:
        if isinstance(v, dt.date):
            return v
        if isinstance(v, str):
            return dt.date.fromisoformat(v[:10])
        raise ValueError(f"Cannot parse date from {v!r}")


class ForecastDrivers(StrictModel):
    readiness: list[str] = Field(default_factory=list)
    overreach_risk: list[str] = Field(default_factory=list)


class ForecastReadiness(StrictModel):
    score: float
    status: Literal["primed", "steady", "fatigued"]


class ForecastRisk(StrictModel):
    score: float
    level: Literal["low", "moderate", "high"]


class ForecastResultArtifact(StrictModel):
    date: dt.date
    readiness: ForecastReadiness
    overreach_risk: ForecastRisk
    inputs: ForecastInputs
    drivers: ForecastDrivers

    @field_validator("date", mode="before")
    @classmethod
    def _parse_date(cls, v: Any) -> dt.date:
        if isinstance(v, dt.date):
            return v
        if isinstance(v, str):
            return dt.date.fromisoformat(v[:10])
        raise ValueError(f"Cannot parse date from {v!r}")


class ForecastArtifact(StrictModel):
    generated_at: str
    result: ForecastResultArtifact
