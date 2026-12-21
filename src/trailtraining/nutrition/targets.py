"""Daily fueling targets driven by the training plan.

Ranges follow the sports-nutrition consensus (ACSM / Academy of Nutrition and
Dietetics / Dietitians of Canada position stand, and IOC guidance):

    Carbohydrate per day (g per kg body weight)
        light (low intensity, under ~1 h) ........ 3-5
        moderate (~1 h/day) ...................... 5-7
        high (1-3 h/day moderate-high intensity) . 6-10
        very high (4+ h/day) ..................... 8-12
    Protein: 1.2-2.0 g/kg/day, about 0.3 g/kg (20-40 g) per meal.
    During exercise: none needed under ~1 h; 30-60 g carbohydrate/h for
    1-2.5 h; up to 60-90 g/h beyond that (practised in training).

Safety rules: no calorie targets, no deficits or weight-loss goals, no
supplement advice. These are general guidelines, not medical advice.
"""

from __future__ import annotations

import os
import statistics
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any, Optional

from trailtraining.analysis.labels import RUN_SPORTS
from trailtraining.analysis.wellness import latest_weight_kg
from trailtraining.util.dates import _as_date

DAY_BANDS: dict[str, tuple[float, float]] = {
    "rest": (3.0, 5.0),
    "light": (3.0, 5.0),
    "moderate": (5.0, 7.0),
    "high": (6.0, 10.0),
    "very_high": (8.0, 12.0),
}
BAND_LABELS = {
    "rest": "lighter-carb day",
    "light": "lighter-carb day",
    "moderate": "moderate-carb day",
    "high": "higher-carb day",
    "very_high": "very high-carb day",
}
PROTEIN_G_PER_KG = (1.2, 2.0)
PROTEIN_PER_MEAL_G_PER_KG = 0.3

SAFETY_NOTES = (
    "General sports-nutrition guidance, not medical advice.",
    "No calorie targets or weight-loss goals are set; eat to fuel your training.",
    "If you have a medical condition, an eating disorder history, or are pregnant, "
    "get advice from a doctor or registered sports dietitian.",
)


@dataclass
class SessionFueling:
    before: Optional[str] = None
    during_carbs_g_per_h: Optional[tuple[int, int]] = None
    during_fluid_ml_per_h: Optional[tuple[int, int]] = None
    during_sodium_mg_per_h: Optional[tuple[int, int]] = None
    during_note: Optional[str] = None
    after: Optional[str] = None


@dataclass
class DayTargets:
    date: str
    session_type: str
    duration_minutes: int
    is_hard_day: bool
    band: str
    band_label: str
    carbs_g_per_kg: tuple[float, float]
    protein_g_per_kg: tuple[float, float]
    carbs_g: Optional[tuple[int, int]] = None
    protein_g: Optional[tuple[int, int]] = None
    session: SessionFueling = field(default_factory=SessionFueling)
    notes: list[str] = field(default_factory=list)


def _env_float(env: Mapping[str, str], name: str) -> Optional[float]:
    raw = (env.get(name) or "").strip()
    try:
        return float(raw) if raw else None
    except ValueError:
        return None


def resolve_weight(
    combined: list[dict[str, Any]], *, env: Optional[Mapping[str, str]] = None
) -> tuple[Optional[float], str]:
    env = os.environ if env is None else env
    override = _env_float(env, "TRAILTRAINING_WEIGHT_KG")
    if override is not None and 25.0 <= override <= 250.0:
        return override, "profile"
    measured = latest_weight_kg(combined)
    if measured is not None:
        return measured, "wellness data"
    return None, "unknown"


def day_band(duration_min: float, *, is_rest: bool, is_hard: bool, session_type: str) -> str:
    if is_rest or duration_min <= 0:
        return "rest"
    if duration_min >= 240:
        return "very_high"
    if duration_min > 90 or (duration_min >= 60 and (is_hard or session_type == "long")):
        return "high"
    if duration_min >= 60 or is_hard:
        return "moderate"
    return "light"


def session_fueling(duration_min: float, *, is_hard: bool, is_rest: bool) -> SessionFueling:
    if is_rest or duration_min <= 0:
        return SessionFueling()
    fuel = SessionFueling()
    if duration_min >= 90 or is_hard:
        fuel.before = "Carb-based meal 1-4 h before (about 1-4 g/kg), or a small carb snack if training early."
    else:
        fuel.before = "Normal meals; a light snack beforehand if you feel hungry."

    if duration_min < 60:
        fuel.during_note = "Water as needed; no fuel required."
    elif duration_min <= 150:
        fuel.during_carbs_g_per_h = (30, 60)
        fuel.during_fluid_ml_per_h = (400, 800)
        fuel.during_note = "Start fueling in the first 30-45 min."
    else:
        fuel.during_carbs_g_per_h = (60, 90)
        fuel.during_fluid_ml_per_h = (400, 800)
        fuel.during_sodium_mg_per_h = (300, 600)
        fuel.during_note = (
            "Practise race fueling: little and often (every 20-30 min); "
            "above ~60 g/h use mixed glucose + fructose products."
        )

    if duration_min >= 90 or is_hard:
        fuel.after = (
            "Within 1-2 h: carbs plus 20-40 g protein. Training again within 8 h? "
            "Aim for about 1-1.2 g/kg carbs per hour for the first 4 h."
        )
    else:
        fuel.after = "Your next normal meal is enough; include some protein."
    return fuel


def _grams(per_kg: tuple[float, float], weight: Optional[float]) -> Optional[tuple[int, int]]:
    if weight is None:
        return None
    return (round(per_kg[0] * weight / 5) * 5, round(per_kg[1] * weight / 5) * 5)


def targets_for_day(
    day: Mapping[str, Any],
    *,
    weight: Optional[float],
    next_day: Optional[Mapping[str, Any]] = None,
) -> DayTargets:
    duration = float(day.get("duration_minutes") or 0)
    is_rest = bool(day.get("is_rest_day")) or duration <= 0
    is_hard = bool(day.get("is_hard_day"))
    session_type = str(day.get("session_type") or ("rest" if is_rest else "easy"))
    band = day_band(duration, is_rest=is_rest, is_hard=is_hard, session_type=session_type)
    notes: list[str] = []

    if next_day is not None:
        next_minutes = float(next_day.get("duration_minutes") or 0)
        if next_minutes >= 150 and band in {"rest", "light", "moderate"}:
            band = "high"
            notes.append(
                f"Tomorrow is a {round(next_minutes)}-min session: lean towards carbs at dinner tonight."
            )

    carbs = DAY_BANDS[band]
    return DayTargets(
        date=str(day.get("date"))[:10],
        session_type=session_type,
        duration_minutes=round(duration),
        is_hard_day=is_hard,
        band=band,
        band_label=BAND_LABELS[band],
        carbs_g_per_kg=carbs,
        protein_g_per_kg=PROTEIN_G_PER_KG,
        carbs_g=_grams(carbs, weight),
        protein_g=_grams(PROTEIN_G_PER_KG, weight),
        session=session_fueling(duration, is_hard=is_hard, is_rest=is_rest),
        notes=notes,
    )


def estimate_race_hours(race: Mapping[str, Any], combined: list[dict[str, Any]]) -> Optional[float]:
    """Rough finish-time estimate from recent runs (1 km of effort per 100 m climbed).

    Uses the median "effort pace" of recent runs, slowed with Riegel's exponent
    for longer distances. Clearly a rough estimate.
    """
    distance = race.get("distance_km")
    if not isinstance(distance, (int, float)) or distance <= 0:
        return None
    gain = float(race.get("elevation_m") or 0)
    race_effort_km = float(distance) + gain / 100.0

    paces: list[tuple[float, float]] = []  # (effort_km, hours)
    for day in combined[-56:]:
        for a in day.get("activities") or []:
            if not isinstance(a, dict) or a.get("sport_type", a.get("type")) not in RUN_SPORTS:
                continue
            km = float(a.get("distance") or 0) / 1000.0
            hours = float(a.get("moving_time") or 0) / 3600.0
            if km >= 5 and hours > 0:
                paces.append((km + float(a.get("total_elevation_gain") or 0) / 100.0, hours))
    if len(paces) < 3:
        return None
    ref_km, ref_h = max(paces, key=lambda p: p[0])  # longest recent effort as reference
    median_pace = statistics.median(h / k for k, h in paces)
    ref_h = max(ref_h, float(median_pace) * ref_km)
    return float(round(ref_h * (race_effort_km / ref_km) ** 1.06, 1))


def race_fueling(
    race: Optional[Mapping[str, Any]],
    combined: list[dict[str, Any]],
    *,
    weight: Optional[float],
    env: Optional[Mapping[str, str]] = None,
) -> Optional[dict[str, Any]]:
    if not race or not race.get("race_date"):
        return None
    env = os.environ if env is None else env
    hours = _env_float(env, "TRAILTRAINING_RACE_HOURS")
    source = "profile" if hours else "estimated from recent runs"
    if hours is None:
        hours = estimate_race_hours(race, combined)
    if hours is None:
        source = "unknown"

    plan: dict[str, Any] = {
        "race_date": race.get("race_date"),
        "distance_km": race.get("distance_km"),
        "elevation_m": race.get("elevation_m"),
        "expected_hours": hours,
        "expected_hours_source": source,
        "carb_loading": (
            "For races over ~90 min: 10-12 g/kg carbs per day for the 36-48 h before, "
            "with lower-fibre foods."
        ),
        "race_morning": "1-4 g/kg carbs 1-4 h before the start; familiar foods only.",
        "notes": [
            "Nothing new on race day: rehearse the plan on long runs.",
            "Plan for aid-station spacing and carry enough between them.",
        ],
    }
    if hours is not None:
        carbs_h = (30, 60) if hours <= 2.5 else (60, 90)
        plan["during_carbs_g_per_h"] = carbs_h
        plan["during_fluid_ml_per_h"] = (400, 800)
        plan["during_sodium_mg_per_h"] = (300, 600) if hours > 2 else None
        plan["total_carbs_g"] = (round(carbs_h[0] * hours), round(carbs_h[1] * hours))
    if weight is not None:
        plan["carb_loading_g_per_day"] = (round(10 * weight), round(12 * weight))
    return plan


def build_nutrition_targets(
    plan: Optional[dict[str, Any]],
    combined: list[dict[str, Any]],
    *,
    goal: str = "",
    today: Optional[date] = None,
    env: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    from trailtraining.analysis.race import parse_race_goal

    env = os.environ if env is None else env
    today = today or date.today()
    weight, weight_source = resolve_weight(combined, env=env)

    plan_days = [
        d
        for d in ((plan or {}).get("plan") or {}).get("days") or []
        if isinstance(d, dict) and (pd := _as_date(d.get("date"))) is not None and pd >= today
    ]
    plan_days.sort(key=lambda d: str(d.get("date")))
    by_date = {str(d.get("date"))[:10]: d for d in plan_days}
    days = []
    for d in plan_days:
        nxt = by_date.get(((_as_date(d.get("date")) or today) + timedelta(days=1)).isoformat())
        days.append(asdict(targets_for_day(d, weight=weight, next_day=nxt)))

    race = parse_race_goal(goal, today=today) if goal else {}
    return {
        "generated_for": today.isoformat(),
        "weight_kg": weight,
        "weight_source": weight_source,
        "diet_notes": (env.get("TRAILTRAINING_DIET_NOTES") or "").strip(),
        "units": "carbs/protein as g per kg body weight per day; grams when weight is known",
        "days": days,
        "race_fueling": race_fueling(race, combined, weight=weight, env=env),
        "safety": list(SAFETY_NOTES),
    }


def fueling_one_liner(day: Mapping[str, Any]) -> str:
    """Short text for the daily brief and calendar events."""
    lo, hi = day["carbs_g_per_kg"]
    grams = day.get("carbs_g")
    carbs = f"{lo:g}-{hi:g} g/kg carbs" + (f" (~{grams[0]}-{grams[1]} g)" if grams else "")
    parts = [f"{day['band_label'].capitalize()}: {carbs}"]
    session = day.get("session") or {}
    if session.get("during_carbs_g_per_h"):
        c_lo, c_hi = session["during_carbs_g_per_h"]
        parts.append(f"during: {c_lo}-{c_hi} g carbs/h")
    return "; ".join(parts)


def fueling_details(day: Mapping[str, Any]) -> list[str]:
    lines = [fueling_one_liner(day)]
    p_lo, p_hi = day["protein_g_per_kg"]
    pg = day.get("protein_g")
    lines.append(
        f"Protein: {p_lo:g}-{p_hi:g} g/kg"
        + (f" (~{pg[0]}-{pg[1]} g)" if pg else "")
        + ", spread over 4-5 meals"
    )
    session = day.get("session") or {}
    if session.get("before"):
        lines.append(f"Before: {session['before']}")
    during = []
    if session.get("during_carbs_g_per_h"):
        during.append("{}-{} g carbs/h".format(*session["during_carbs_g_per_h"]))
    if session.get("during_fluid_ml_per_h"):
        during.append("{}-{} ml fluid/h".format(*session["during_fluid_ml_per_h"]))
    if session.get("during_sodium_mg_per_h"):
        during.append("{}-{} mg sodium/h".format(*session["during_sodium_mg_per_h"]))
    note = session.get("during_note")
    if during or note:
        text = ", ".join(during)
        if note:
            text = f"{text}. {note}" if text else str(note)
        lines.append(f"During: {text}")
    if session.get("after"):
        lines.append(f"After: {session['after']}")
    lines.extend(day.get("notes") or [])
    return lines


def nutrition_prompt_section(
    targets: dict[str, Any], *, status_flags: list[dict[str, Any]]
) -> list[str]:
    import json

    lines = [
        "## Fueling targets (computed in code from the upcoming plan; follow them)",
        json.dumps(
            {
                k: targets.get(k)
                for k in ("weight_kg", "weight_source", "diet_notes", "days", "race_fueling")
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "",
        "## Nutrition safety rules (mandatory)",
        "- Never set calorie targets, deficits, or weight-loss goals; fuel the training.",
        "- No supplement recommendations beyond everyday sports foods (gels, drinks, bars).",
        "- Respect the diet notes exactly (allergies, vegetarian, budget, cooking time).",
    ]
    if any(f.get("code") == "under_fueling" for f in status_flags):
        lines.append(
            "- Status shows a possible under-fueling pattern: do not restrict anything; "
            "encourage regular meals and suggest checking with a sports dietitian or doctor."
        )
    lines.append("")
    return lines
