"""Structured training goals.

The athlete describes a goal in plain words ("Gran fondo 160 km, 2500 m climbing,
June 14 2027, 8 h/week"). It's turned once into a ``Goal`` (by the AI with
``trailtraining goal set``, or by a built-in parser), confirmed, and saved as
``goals.json`` next to the profile's settings. Everything else reads the
structured goal: the coach prompt and goal brief, the plan evaluator, race
readiness and fueling.

Several goals can be ranked A / B / C. The "main" goal is the nearest upcoming
A goal (or the nearest goal when none is ranked A); other goals inside the
planning window are handled as tune-up events.

Without a goals.json, TRAILTRAINING_PRIMARY_GOAL (free text) is parsed with the
built-in parser, so older profiles keep working.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional

from trailtraining import sports as sport_data
from trailtraining.util.errors import ConfigError
from trailtraining.util.state import atomic_write_text

log = logging.getLogger(__name__)

GOALS_FILE = "goals.json"
PRIORITIES = ("A", "B", "C")
EVENT_KINDS = ("race", "event", "trip", "general")
EXPERIENCE = ("", "new", "intermediate", "experienced")


@dataclass
class Leg:
    sport: str  # family: swim / ride / run ...
    distance_km: Optional[float] = None


@dataclass
class Event:
    kind: str = "general"  # race / event / trip / general
    name: str = ""
    date: Optional[str] = None  # YYYY-MM-DD
    approximate_date: bool = False
    tentative: bool = False  # not signed up yet / date may move
    distance_km: Optional[float] = None
    elevation_m: Optional[float] = None
    target_time: str = ""  # free text, e.g. "sub 3:30" or "under 6 h"
    expected_hours: Optional[float] = None  # the athlete's own estimate, when given
    legs: list[Leg] = field(default_factory=list)

    def as_date(self) -> Optional[dt.date]:
        if not self.date:
            return None
        try:
            return dt.date.fromisoformat(self.date[:10])
        except ValueError:
            return None


@dataclass
class Goal:
    text: str = ""
    sports: list[str] = field(default_factory=list)  # families, primary first
    profile: str = "generic"  # sport_data.PROFILES key
    event: Event = field(default_factory=Event)
    priority: str = "A"
    focus: str = ""  # what success looks like: "finish comfortably", "sub 3:30", "podium"
    weekly_hours: Optional[float] = None
    days_per_week: Optional[int] = None
    experience: str = ""
    notes: str = ""  # constraints, injuries, equipment, preferences

    # --- helpers --------------------------------------------------------------------
    @property
    def sport_profile(self) -> sport_data.SportProfile:
        return sport_data.get_profile(self.profile)

    def days_to_event(self, today: Optional[date] = None) -> Optional[int]:
        d = self.event.as_date()
        return None if d is None else (d - (today or date.today())).days

    def is_past(self, today: Optional[date] = None) -> bool:
        days = self.days_to_event(today)
        return days is not None and days < 0

    def title(self) -> str:
        e = self.event
        if e.name:
            return e.name
        if e.kind == "general":
            return self.focus or self.text or f"General {self.sport_profile.name.lower()} fitness"
        bits = []
        if e.distance_km:
            bits.append(f"{e.distance_km:g} km")
        bits.append(self.sport_profile.name.lower())
        bits.append(e.kind if e.kind != "event" else "event")
        return " ".join(bits)

    def summary(self) -> str:
        """One line used as the plan's primary goal and in the evaluator prompt."""
        e = self.event
        details = []
        if e.legs:
            details.append(
                " / ".join(
                    f"{leg.sport} {leg.distance_km:g} km" if leg.distance_km else leg.sport
                    for leg in e.legs
                )
            )
        elif e.distance_km and e.name:
            details.append(f"{e.distance_km:g} km")
        if e.elevation_m:
            details.append(f"{e.elevation_m:g} m climbing")
        line = self.title() + (f" - {', '.join(details)}" if details else "")
        if e.date:
            line += " (tentative)" if e.tentative else ""
            line += (" around " if e.approximate_date else " on ") + e.date
        extras = []
        if self.focus and self.focus != self.title():
            extras.append(f"goal: {self.focus}")
        if e.target_time:
            extras.append(f"target {e.target_time}")
        sport_names = ", ".join(self.sports) if self.sports else ""
        if sport_names:
            extras.append(f"sports: {sport_names}")
        if self.weekly_hours:
            extras.append(f"~{self.weekly_hours:g} h/week")
        if self.days_per_week:
            extras.append(f"{self.days_per_week} days/week")
        if self.experience:
            extras.append(f"{self.experience} athlete")
        return line + (f" ({'; '.join(extras)})" if extras else "")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Goal:
        ev = dict(raw.get("event") or {})
        legs = [Leg(**leg) for leg in ev.pop("legs", []) or [] if isinstance(leg, dict)]
        known_ev = {k: v for k, v in ev.items() if k in Event.__dataclass_fields__}
        g = cls(
            **{k: v for k, v in raw.items() if k in cls.__dataclass_fields__ and k not in {"event"}}
        )
        g.event = Event(**known_ev, legs=legs)
        return normalize(g)


@dataclass
class GoalSet:
    goals: list[Goal] = field(default_factory=list)
    source: str = "none"  # "file", "settings" or "none"

    def __bool__(self) -> bool:
        return bool(self.goals)

    def upcoming(self, today: Optional[date] = None) -> list[Goal]:
        """Goals that aren't over, ordered by date (undated goals last)."""
        today = today or date.today()
        live = [g for g in self.goals if not g.is_past(today)]
        return sorted(
            live, key=lambda g: (g.event.as_date() or date.max, PRIORITIES.index(g.priority))
        )

    def main(self, today: Optional[date] = None) -> Optional[Goal]:
        live = self.upcoming(today)
        for prio in PRIORITIES:
            for g in live:
                if g.priority == prio:
                    return g
        return None

    def focus_event(self, today: Optional[date] = None) -> Optional[Goal]:
        """The dated event training points at: the main goal, or the next dated goal."""
        main = self.main(today)
        if main is not None and main.event.as_date() is not None:
            return main
        return next((g for g in self.upcoming(today) if g.event.as_date() is not None), None)

    def past(self, today: Optional[date] = None) -> list[Goal]:
        return [g for g in self.goals if g.is_past(today)]

    def families(self, today: Optional[date] = None) -> list[str]:
        out: list[str] = []
        for g in self.upcoming(today) or self.goals:
            for f in g.sports:
                if f not in out:
                    out.append(f)
        return out


# --- normalisation ---------------------------------------------------------------------


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if v > 0 else None
    if isinstance(v, str):
        try:
            f = float(v.strip())
            return f if f > 0 else None
        except ValueError:
            return None
    return None


def _family(word: str) -> str:
    w = (word or "").strip().lower()
    if w in sport_data.FAMILY_WORDS:
        return w
    aliases = {
        "bike": "ride",
        "cycling": "ride",
        "cycle": "ride",
        "running": "run",
        "trail": "run",
        "trail running": "run",
        "swimming": "swim",
        "rowing": "row",
        "skiing": "ski",
        "hiking": "hike",
        "walking": "hike",
    }
    if w in aliases:
        return aliases[w]
    for fam, words in sport_data.FAMILY_WORDS.items():
        if w in words:
            return fam
    return w if w else ""


def normalize(goal: Goal) -> Goal:
    goal.sports = [f for f in dict.fromkeys(_family(s) for s in goal.sports) if f]
    for leg in goal.event.legs:
        leg.sport = _family(leg.sport) or leg.sport
        leg.distance_km = _num(leg.distance_km)
    if not goal.sports and goal.event.legs:
        goal.sports = list(dict.fromkeys(leg.sport for leg in goal.event.legs))
    goal.priority = (goal.priority or "A").strip().upper()[:1]
    if goal.priority not in PRIORITIES:
        goal.priority = "A"
    if goal.event.date and goal.event.as_date() is None:
        goal.event.date = None
    if goal.event.kind not in EVENT_KINDS:
        goal.event.kind = "race" if goal.event.date else "general"
    goal.experience = goal.experience if goal.experience in EXPERIENCE else ""
    goal.event.distance_km = _num(goal.event.distance_km)
    goal.event.elevation_m = _num(goal.event.elevation_m)
    goal.event.expected_hours = _num(goal.event.expected_hours)
    goal.weekly_hours = _num(goal.weekly_hours)
    dpw = _num(goal.days_per_week)
    goal.days_per_week = int(dpw) if dpw and dpw <= 7 else None
    if goal.event.date and goal.event.as_date() is None:
        goal.event.date = None
    if not goal.profile or goal.profile not in sport_data.PROFILES or goal.profile == "generic":
        hint = " ".join([goal.text, goal.event.name, goal.focus])
        goal.profile = sport_data.profile_for_families(goal.sports, hint=hint)
    if goal.profile == "triathlon" and not goal.event.legs:
        goal.event.legs = [Leg("swim"), Leg("ride"), Leg("run")]
    return goal


# --- built-in parser -------------------------------------------------------------------

# Named events and standard distances: (pattern, name, sports, distance_km, legs)
_Named = tuple[str, str, tuple[str, ...], Optional[float], tuple[tuple[str, float], ...]]
_TRI = ("swim", "ride", "run")
_NAMED: tuple[_Named, ...] = (
    (
        r"\bironman\s*70\.3\b|\b70\.3\b|half[\s-]?ironman|middle[\s-]distance tri",
        "70.3 triathlon",
        _TRI,
        None,
        (("swim", 1.9), ("ride", 90.0), ("run", 21.1)),
    ),
    (
        r"\bironman\b|full[\s-]?distance tri|\b140\.6\b",
        "Full-distance triathlon",
        _TRI,
        None,
        (("swim", 3.8), ("ride", 180.0), ("run", 42.2)),
    ),
    (
        r"olympic(?:[\s-]distance)?\s+tri|standard[\s-]distance tri",
        "Olympic triathlon",
        _TRI,
        None,
        (("swim", 1.5), ("ride", 40.0), ("run", 10.0)),
    ),
    (
        r"sprint\s+tri",
        "Sprint triathlon",
        _TRI,
        None,
        (("swim", 0.75), ("ride", 20.0), ("run", 5.0)),
    ),
    (r"\btri(?:athlon)?\b", "Triathlon", _TRI, None, ()),
    (r"\bduathlon\b", "Duathlon", ("run", "ride"), None, ()),
    (r"\bgran\s*fondo\b", "Gran fondo", ("ride",), None, ()),
    (r"\bmetric century\b", "Metric century", ("ride",), 100.0, ()),
    (r"\bcentury\b", "Century ride", ("ride",), 160.9, ()),
    (r"\bvasaloppet\b", "Vasaloppet", ("ski",), 90.0, ()),
    (r"half[\s-]marathon", "Half marathon", ("run",), 21.1, ()),
    (r"\bmarathon\b", "Marathon", ("run",), 42.2, ()),
    (r"\bparkrun\b", "parkrun", ("run",), 5.0, ()),
)
_EVENT_WORDS = ("fondo", "sportive", "century", "charity", "tour", "challenge")
_RACE_WORDS = (
    "race",
    "marathon",
    "ultra",
    "triathlon",
    "tri ",
    "ironman",
    "fondo",
    "sportive",
    "century",
    "event",
    "competition",
    "championship",
    "parkrun",
    "tt",
    "time trial",
    "crit",
    "regatta",
    "vasaloppet",
    "duathlon",
)
_TRIP_WORDS = ("trip", "trek", "camino", "summit", "expedition", "tour", "hike the", "climb ")
_EXPERIENCE_WORDS = {
    "new": ("beginner", "first ", "new to", "novice", "couch"),
    "experienced": ("experienced", "advanced", "competitive", "elite", "years of"),
    "intermediate": ("intermediate",),
}


def _word_search(words: tuple[str, ...], low: str) -> bool:
    return any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low) for w in words)


def parse_goal_text(text: str, *, today: Optional[date] = None) -> Goal:
    """Turn free text into a Goal without the AI (good enough for common goals)."""
    from trailtraining.llm.shared import parse_race_context

    today = today or date.today()
    raw = (text or "").strip()
    low = f" {raw.lower()} "
    g = Goal(text=raw)

    families: list[str] = []
    distance: Optional[float] = None
    legs: list[Leg] = []
    for pattern, name, fams, dist, leg_spec in _NAMED:
        if re.search(pattern, low):
            g.event.name = g.event.name or name
            families.extend(fams)
            if dist and distance is None:
                distance = dist
            if leg_spec and not legs:
                legs = [Leg(s, d) for s, d in leg_spec]
            if leg_spec or fams == ("swim", "ride", "run"):
                break
    for fam, words in sport_data.FAMILY_WORDS.items():
        if fam != "strength" and _word_search(words, low):
            families.append(fam)
    g.sports = list(dict.fromkeys(families))

    m = re.search(r"\b(\d{1,4}(?:\.\d+)?)\s*(k|km|kms|kilometers?|kilometres?)\b", low)
    if m:
        distance = float(m.group(1))
    else:
        m = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*(mi|miles?)\b", low)
        if m:
            distance = round(float(m.group(1)) * 1.609, 1)

    elevation: Optional[float] = None
    m = re.search(
        r"\b(\d{1,2}[,.]?\d{3}|\d{2,4})\s*(m|meters|metres|ft|feet)\b(?!\s*(?:swim|race))", low
    )
    if m:
        value = float(m.group(1).replace(",", "").replace(".", ""))
        elevation = round(value * 0.3048) if m.group(2) in {"ft", "feet"} else value
        if g.sports == ["swim"] and distance is None:  # "1500m swim" is a distance
            distance, elevation = value / 1000.0, None

    m = re.search(
        r"\b(?:sub|under|below|in|target|about|around|roughly)\s*(\d{1,2}:\d{2}(?::\d{2})?|\d{1,2}(?:\.\d+)?\s*(?:h|hrs?|hours?))\b"
        r"(?!\s*(?:/|per|a|each)\s*(?:week|wk|day))",
        low,
    )
    if m:
        g.event.target_time = m.group(0).strip()

    m = re.search(r"(\d{1,2}(?:\.\d+)?)\s*(?:h|hrs?|hours?)\s*(?:/|per|a|each)\s*(?:week|wk)", low)
    if m:
        g.weekly_hours = float(m.group(1))
        if g.event.target_time and g.event.target_time.endswith(m.group(0).strip()):
            g.event.target_time = ""
    m = re.search(r"\b([1-7])\s*(?:days?|sessions?)\s*(?:/|per|a|each)\s*week", low)
    if m:
        g.days_per_week = int(m.group(1))
    m = re.search(r"\b([abc])[\s-](?:race|goal|priority)\b", low)
    if m:
        g.priority = m.group(1).upper()
    for level, words in _EXPERIENCE_WORDS.items():
        if any(w in low for w in words):
            g.experience = level
            break

    ctx = parse_race_context(raw, today=today) if raw else {}
    if not ctx and raw:
        ctx = _past_date(raw)
    if ctx.get("race_date"):
        g.event.date = ctx["race_date"]
        g.event.approximate_date = bool(ctx.get("is_approximate"))

    g.event.tentative = bool(
        g.event.date
        and re.search(
            r"\btentative|\bmaybe\b|\bnot sure\b|\bsome(?:time|where) around\b"
            r"|(?:not|haven'?t|havent)\s+(?:yet\s+)?signed up",
            low,
        )
    )
    g.event.distance_km = distance
    g.event.elevation_m = elevation
    g.event.legs = legs
    if g.event.date or distance or legs:
        if any(w in low for w in _TRIP_WORDS) and not any(w in low for w in _RACE_WORDS):
            g.event.kind = "trip"
        elif any(w in low for w in _EVENT_WORDS) and " race" not in low:
            g.event.kind = "event"
        elif any(w in low for w in _RACE_WORDS) or distance or legs:
            g.event.kind = "race"
        else:
            g.event.kind = "event"
    else:
        g.event.kind = "general"
        g.focus = raw
    return normalize(g)


def _past_date(text: str) -> dict[str, Any]:
    """parse_race_context ignores past dates; keep them so past goals are recognised."""
    from trailtraining.llm.shared import parse_race_context

    old = parse_race_context(text, today=date(1970, 1, 1))
    return {k: old[k] for k in ("race_date", "is_approximate") if k in old}


# --- AI extraction -----------------------------------------------------------------------

GOAL_SCHEMA: dict[str, Any] = {
    "name": "training_goal",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "sports",
            "event",
            "priority",
            "focus",
            "weekly_hours",
            "days_per_week",
            "experience",
            "notes",
            "missing",
        ],
        "properties": {
            "sports": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Sport families in order of importance: run, ride, swim, row, "
                "ski, hike, paddle, strength, or another single word.",
            },
            "event": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "kind",
                    "name",
                    "date",
                    "approximate_date",
                    "tentative",
                    "distance_km",
                    "elevation_m",
                    "target_time",
                    "expected_hours",
                    "legs",
                ],
                "properties": {
                    "kind": {"type": "string", "enum": list(EVENT_KINDS)},
                    "name": {"type": "string"},
                    "date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
                    "approximate_date": {"type": "boolean"},
                    "tentative": {
                        "type": "boolean",
                        "description": "Not signed up yet, or the date may move.",
                    },
                    "distance_km": {"type": ["number", "null"]},
                    "elevation_m": {"type": ["number", "null"]},
                    "target_time": {"type": "string"},
                    "expected_hours": {"type": ["number", "null"]},
                    "legs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["sport", "distance_km"],
                            "properties": {
                                "sport": {"type": "string"},
                                "distance_km": {"type": ["number", "null"]},
                            },
                        },
                    },
                },
            },
            "priority": {"type": "string", "enum": list(PRIORITIES)},
            "focus": {"type": "string"},
            "weekly_hours": {"type": ["number", "null"]},
            "days_per_week": {"type": ["integer", "null"]},
            "experience": {"type": "string", "enum": list(EXPERIENCE)},
            "notes": {"type": "string"},
            "missing": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Short questions for information that matters but wasn't given.",
            },
        },
    },
}

_EXTRACT_INSTRUCTIONS = """You turn an athlete's training goal into structured fields.
Today is {today}.

Rules:
- Only use what the athlete wrote. Never invent dates, distances, climbing or targets: use null or "".
- sports: sport families in order of importance (run, ride, swim, row, ski, hike, paddle,
  strength, or one other word). Trail running and road running are both "run".
- event.kind: "race" for a race or timed event, "event" for a non-competitive event such as a
  sportive or charity ride, "trip" for a trek or adventure, "general" when there is no event.
- Multisport events (triathlon, duathlon, swimrun...) list each leg in order with its distance
  when known; standard distances (sprint, olympic, 70.3, full) may be filled in.
- Convert miles to km and feet to metres. A date without a year is the next occurrence; a
  month without a day sets approximate_date=true and uses the last day of that month.
  "Around July 15" names a day: use July 15, not the end of the month.
- tentative: true when the athlete isn't signed up yet or says the event or date isn't fixed.
- target_time: any finish time the athlete mentions for the event, exact or rough ("about 3 hours",
  "sub 3:30"). Hours per week are weekly_hours, never a target.
- Don't ask about anything already answered, and don't write that something is missing or not set.
- focus: what success means to the athlete in a few words ("finish comfortably", "sub 3:30",
  "get back into shape").
- notes: constraints, injuries, equipment, schedule or preferences that matter for planning.
- priority: "A" unless the athlete says it's a secondary or tune-up event.
- missing: up to 3 short questions about things that would change the plan a lot and weren't
  given (e.g. hours per week, experience, the event date). Empty when nothing important is missing.
"""


def extract_goal_with_ai(
    text: str, *, today: Optional[date] = None, client: Any = None, model: Optional[str] = None
) -> tuple[Goal, list[str]]:
    """Ask the model to structure the goal. Returns the goal and follow-up questions."""
    from trailtraining.llm.defaults import DEFAULT_SOFT_EVAL_MODEL
    from trailtraining.llm.shared import (
        call_with_schema,
        extract_json_object,
        make_openrouter_client,
    )

    today = today or date.today()
    client = client or make_openrouter_client()
    model = (
        model
        or os.getenv("TRAILTRAINING_GOAL_MODEL")
        or os.getenv("TRAILTRAINING_SOFT_EVAL_MODEL")
        or DEFAULT_SOFT_EVAL_MODEL
    )
    kwargs = {
        "model": model,
        "instructions": _EXTRACT_INSTRUCTIONS.format(today=today.isoformat()),
        "input": f"Athlete's goal:\n{text.strip()}",
    }
    resp = call_with_schema(client, kwargs, GOAL_SCHEMA)
    out = getattr(resp, "output_text", None) or str(resp)
    data = json.loads(extract_json_object(out))
    missing = [str(q).strip() for q in data.pop("missing", []) or [] if str(q).strip()][:3]
    goal = Goal.from_dict({**data, "text": text.strip()})
    # The parser is good at numbers; let it fill anything the model left out.
    fallback = parse_goal_text(text, today=today)
    _fill_gaps(goal, fallback)
    return normalize(goal), missing


def _fill_gaps(goal: Goal, other: Goal) -> None:
    e, o = goal.event, other.event
    if not goal.sports:
        goal.sports = list(other.sports)
    for name in ("date", "distance_km", "elevation_m"):
        if getattr(e, name) in (None, "") and getattr(o, name) not in (None, ""):
            setattr(e, name, getattr(o, name))
            if name == "date":
                e.approximate_date = o.approximate_date
    # "around July 15" names a day: keep it instead of the end of the month.
    if o.date and not o.approximate_date and e.approximate_date and e.date != o.date:
        e.date, e.approximate_date = o.date, False
    if not e.target_time and o.target_time:
        e.target_time = o.target_time
    if not e.legs and o.legs:
        e.legs = list(o.legs)
    if e.kind == "general" and o.kind != "general":
        e.kind = o.kind
    if goal.weekly_hours is None:
        goal.weekly_hours = other.weekly_hours
    if goal.days_per_week is None:
        goal.days_per_week = other.days_per_week


# --- storage -----------------------------------------------------------------------------


def goals_path(profile: Optional[str] = None) -> Path:
    from trailtraining import home

    return home.goals_file(profile)


def load_goals(profile: Optional[str] = None, *, today: Optional[date] = None) -> GoalSet:
    path = goals_path(profile)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(
                message=f"Could not read {path}: {exc}",
                hint='Fix the file, or run `trailtraining goal set "..."` to write a new one.',
            ) from exc
        items = raw.get("goals") if isinstance(raw, dict) else raw
        goals = [Goal.from_dict(g) for g in items or [] if isinstance(g, dict)]
        return GoalSet(goals, source="file")
    text = (os.getenv("TRAILTRAINING_PRIMARY_GOAL") or "").strip()
    if text:
        return GoalSet([parse_goal_text(text, today=today)], source="settings")
    return GoalSet([], source="none")


def save_goals(goals: list[Goal], profile: Optional[str] = None) -> Path:
    path = goals_path(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "goals": [g.to_dict() for g in goals]}
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return path


def active_goals(today: Optional[date] = None) -> GoalSet:
    """Goals for the current profile; never raises (a broken file just means no goals)."""
    try:
        return load_goals(today=today)
    except ConfigError as exc:
        log.warning("%s", exc)
        return GoalSet([], source="none")


def goals_for(goal_input: Any, *, today: Optional[date] = None) -> GoalSet:
    """Normalise what callers pass as "the goal" into a GoalSet.

    Empty text, or text that is one of the saved goals' one-line summaries, means the
    profile's goals. Any other text (e.g. ``--goal``, or an older plan's goal) is parsed.
    """
    if isinstance(goal_input, GoalSet):
        return goal_input
    if isinstance(goal_input, Goal):
        return GoalSet([goal_input], source="object")
    text = str(goal_input or "").strip()
    active = active_goals(today)
    if not text or any(text in {g.summary(), g.text} for g in active.goals):
        return active
    return GoalSet([parse_goal_text(text, today=today)], source="text")


def resolve_style_and_goal(
    explicit_style: Optional[str] = None,
    explicit_goal: Optional[str] = None,
    *,
    today: Optional[date] = None,
) -> tuple[str, str]:
    """The (sport profile id, one-line goal) a coach run should use.

    Precedence: explicit arguments > TRAILTRAINING_COACH_STYLE > the main goal.
    """
    goal_text = (explicit_goal or "").strip()
    goals = goals_for(goal_text, today=today)
    main = goals.main(today)
    env_style = (os.getenv("TRAILTRAINING_COACH_STYLE") or "").strip()
    style_raw = explicit_style or env_style
    style = (
        sport_data.normalize_profile_id(style_raw)
        if style_raw
        else (main.profile if main else "generic")
    )
    if not goal_text:
        goal_text = main.summary() if main else ""
    if not goal_text:
        goal_text = default_goal_line(style)
    return style, goal_text


def default_goal_line(style: str) -> str:
    profile = sport_data.get_profile(style)
    if profile.id == "generic":
        return "to become a fitter, healthier endurance athlete"
    return f"to become a fitter, faster {profile.athlete_word}"


def describe_goal(goal: Goal, *, today: Optional[date] = None) -> list[str]:
    """Human-readable lines for `goal show` and the confirmation step."""
    e = goal.event
    lines = [f"[{goal.priority}] {goal.title()}"]
    lines.append(
        f"    Sports:  {', '.join(goal.sports) or 'not specified'}  (coach profile: {goal.sport_profile.name})"
    )
    if e.kind != "general":
        lines.append(f"    Type:    {e.kind}")
    if e.date:
        days = goal.days_to_event(today)
        when = f"{e.date}{' (approximate)' if e.approximate_date else ''}"
        when += " (tentative)" if e.tentative else ""
        if days is not None:
            when += f" - in {days} days" if days >= 0 else " - already past"
        lines.append(f"    Date:    {when}")
    if e.legs:
        legs = ", ".join(
            f"{leg.sport} {leg.distance_km:g} km" if leg.distance_km else leg.sport
            for leg in e.legs
        )
        lines.append(f"    Legs:    {legs}")
    elif e.distance_km:
        lines.append(f"    Distance: {e.distance_km:g} km")
    if e.elevation_m:
        lines.append(f"    Climbing: {e.elevation_m:g} m")
    if e.target_time:
        lines.append(f"    Target:  {e.target_time}")
    if goal.focus:
        lines.append(f"    Focus:   {goal.focus}")
    if goal.weekly_hours or goal.days_per_week:
        budget = []
        if goal.weekly_hours:
            budget.append(f"{goal.weekly_hours:g} h/week")
        if goal.days_per_week:
            budget.append(f"{goal.days_per_week} days/week")
        lines.append(f"    Time:    {', '.join(budget)}")
    if goal.experience:
        lines.append(f"    Level:   {goal.experience}")
    if goal.notes:
        lines.append(f"    Notes:   {goal.notes}")
    return lines
