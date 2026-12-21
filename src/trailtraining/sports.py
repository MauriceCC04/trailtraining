"""Sport reference data: what the coach, the checks and the evaluator need to know per sport.

Each entry is data, not a prompt. The coach prompt, the goal brief, race-readiness
checks and the plan evaluator read from here, so supporting a new sport means
adding one ``SportProfile`` to ``PROFILES`` (and its Strava activity types to
``FAMILY_BY_SPORT_TYPE`` if they're new). Anything without an entry falls back to
``generic``.

Numbers are common coaching rules of thumb, used as guidance and reported as
such, never as hard limits.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Optional

# --- activity families --------------------------------------------------------------
# Strava sport_type -> family. The family is what goals, labels and checks talk about.
FAMILY_BY_SPORT_TYPE: dict[str, str] = {
    "Run": "run",
    "VirtualRun": "run",
    "TrailRun": "run",
    "Hike": "hike",
    "Walk": "hike",
    "Snowshoe": "hike",
    "Ride": "ride",
    "VirtualRide": "ride",
    "GravelRide": "ride",
    "MountainBikeRide": "ride",
    "EMountainBikeRide": "ride",
    "EBikeRide": "ride",
    "Velomobile": "ride",
    "Handcycle": "ride",
    "Swim": "swim",
    "Rowing": "row",
    "VirtualRow": "row",
    "Canoeing": "paddle",
    "Kayaking": "paddle",
    "StandUpPaddling": "paddle",
    "NordicSki": "ski",
    "BackcountrySki": "ski",
    "RollerSki": "ski",
    "AlpineSki": "ski",
    "Snowboard": "ski",
    "InlineSkate": "skate",
    "IceSkate": "skate",
    "WeightTraining": "strength",
    "Crossfit": "strength",
    "Workout": "strength",
    "HighIntensityIntervalTraining": "strength",
    "Yoga": "mobility",
    "Pilates": "mobility",
    "RockClimbing": "climb",
}

# Words in a goal or a plan day that name a family.
FAMILY_WORDS: dict[str, tuple[str, ...]] = {
    "run": (
        "run",
        "running",
        "runner",
        "marathon",
        "jog",
        "5k",
        "10k",
        "parkrun",
        "trail",
        "ultra",
    ),
    "ride": (
        "ride",
        "riding",
        "bike",
        "biking",
        "cycling",
        "cyclist",
        "gran fondo",
        "granfondo",
        "fondo",
        "sportive",
        "century",
        "gravel",
        "crit",
        "criterium",
        "ftp",
        "mtb",
        "bikepacking",
    ),
    "swim": ("swim", "swimming", "swimmer", "open water", "pool"),
    "row": ("row", "rowing", "erg", "rower"),
    "ski": ("ski", "skiing", "nordic", "vasaloppet", "skimo", "biathlon"),
    "paddle": ("paddle", "kayak", "canoe", "sup"),
    "hike": ("hike", "hiking", "trek", "trekking", "walk", "walking", "camino", "summit"),
    "strength": ("strength", "gym", "lifting", "weights"),
}


def family_of(sport_type: Optional[str]) -> str:
    if not sport_type:
        return "other"
    return FAMILY_BY_SPORT_TYPE.get(sport_type, "other")


def activity_family(activity: dict[str, object]) -> str:
    for key in ("sport_type", "type"):
        v = activity.get(key)
        if isinstance(v, str) and v:
            return family_of(v)
    return "other"


@dataclass(frozen=True)
class ReadinessCheck:
    """A race-readiness check, evaluated by ``analysis.race``.

    kind:
      longest_session   longest goal-sport session (hours) vs a share of the event duration
      longest_distance  longest goal-sport session (km) vs a share of the event distance
      weekly_climbing   biggest climbing week vs the event's climbing
      weekly_volume     goal-sport hours per week (average of the last 4) vs a floor
      sport_frequency   goal-sport sessions per week (average of the last 4) vs a floor
    """

    kind: str
    family: str
    share: float = 0.0  # of event duration / distance
    cap: Optional[float] = None  # upper bound on the target (hours or km)
    floor: Optional[float] = None  # lower bound on the target
    label: str = ""


@dataclass(frozen=True)
class SportProfile:
    id: str
    name: str
    families: tuple[str, ...]  # goal-sport families; the first is the primary one
    athlete_word: str  # "runner", "cyclist" ...
    # How the coach should talk about sessions in this sport.
    session_words: dict[str, str]  # session_type -> natural name, e.g. "long" -> "long ride"
    key_sessions: tuple[str, ...]
    intensity_measures: tuple[str, ...]
    demands: tuple[str, ...]  # what the event demands; shown in the goal brief
    planning_notes: tuple[str, ...]  # extra rules for the planner
    terrain_examples: str
    # Typical speed for estimating event duration when the athlete has no reference (km/h).
    default_speed_kmh: float = 0.0
    # Extra distance-equivalent per 100 m of climbing when estimating duration (km).
    climb_km_per_100m: float = 0.0
    # Long session caps (hours): what a single long session in this sport usually tops out at.
    long_session_cap_h: float = 3.0
    readiness_checks: tuple[ReadinessCheck, ...] = ()
    # Evaluator: the sport-specific marker(s) for goal alignment.
    specificity_markers: tuple[tuple[str, str, str], ...] = ()  # (id, label, description)
    cross_training_rule: str = ""
    taper_note: str = (
        "Tapers usually cut volume by about 20-50% while keeping short, sharp efforts."
    )
    multisport_legs: tuple[str, ...] = field(default_factory=tuple)


def _words(**kw: str) -> dict[str, str]:
    base = {
        "rest": "rest day",
        "easy": "easy session",
        "aerobic": "aerobic session",
        "long": "long session",
        "tempo": "tempo session",
        "intervals": "interval session",
        "hills": "hill / climbing session",
        "skills": "technique session",
        "strength": "strength session",
        "cross": "cross-training",
    }
    base.update(kw)
    return base


PROFILES: dict[str, SportProfile] = {}


def _add(p: SportProfile) -> None:
    PROFILES[p.id] = p


_add(
    SportProfile(
        id="run",
        name="Running",
        families=("run",),
        athlete_word="runner",
        session_words=_words(
            easy="easy run",
            aerobic="aerobic run",
            long="long run",
            tempo="tempo run",
            intervals="interval run",
            hills="hill repeats",
            skills="drills and strides",
        ),
        key_sessions=(
            "long run",
            "tempo or threshold run",
            "intervals at 5k-10k effort",
            "strides and hill sprints",
        ),
        intensity_measures=("heart rate", "pace", "RPE"),
        demands=("aerobic endurance", "running economy", "sustained pace at race effort"),
        planning_notes=(
            "Most running should be easy; keep 1-2 quality sessions per week.",
            "Grow the long run gradually; it should rarely exceed ~30% of weekly running time.",
            "Add strides or short hill sprints to easy days for economy when recovered.",
        ),
        terrain_examples="road, track, treadmill, flat or rolling route",
        default_speed_kmh=10.0,
        climb_km_per_100m=1.0,
        long_session_cap_h=3.0,
        readiness_checks=(
            ReadinessCheck("longest_distance", "run", share=0.75, cap=32.0, label="long run"),
            ReadinessCheck("sport_frequency", "run", floor=3.0, label="runs per week"),
        ),
        specificity_markers=(
            (
                "run_specificity",
                "Running specificity",
                "Sessions build the running the goal needs: easy volume, a progressing long run "
                "and race-relevant quality, not generic fitness.",
            ),
        ),
        cross_training_rule=(
            "More than one non-running session per week without a stated reason connecting it "
            "to the running goal."
        ),
    )
)

_add(
    SportProfile(
        id="trail",
        name="Trail running",
        families=("run", "hike"),
        athlete_word="trail runner",
        session_words=_words(
            easy="easy run",
            aerobic="aerobic run",
            long="long trail run",
            tempo="tempo run",
            intervals="interval run",
            hills="hill session",
            skills="downhill technique / drills",
        ),
        key_sessions=(
            "long trail run with climbing",
            "uphill intervals or sustained climbs",
            "tempo on rolling terrain",
            "downhill practice",
            "back-to-back long days for ultras",
        ),
        intensity_measures=("heart rate", "RPE", "vertical metres per hour"),
        demands=(
            "aerobic durability over long hours",
            "climbing and descending strength",
            "technical terrain handling",
            "fueling on the move",
        ),
        planning_notes=(
            "Prescribe climbing (metres) as well as time on long and hill days.",
            "Practise race-day fueling on long runs.",
            "Power hiking counts as specific training for steep races.",
            "Include leg strength for descending when the goal has a lot of climbing.",
        ),
        terrain_examples="trails with 100-150 m of climbing, hilly route, technical single-track",
        default_speed_kmh=8.0,
        climb_km_per_100m=1.0,
        long_session_cap_h=5.0,
        readiness_checks=(
            ReadinessCheck(
                "longest_distance", "run", share=0.75, cap=40.0, floor=0.0, label="long run"
            ),
            ReadinessCheck("weekly_climbing", "run", share=1.0, label="climbing week"),
        ),
        specificity_markers=(
            (
                "trail_specificity",
                "Trail specificity",
                "The sessions reflect trail-running demands such as aerobic durability, climbing, "
                "terrain handling, or durability work when appropriate.",
            ),
        ),
        cross_training_rule=(
            "More than one non-running session per week without a stated rationale "
            "connecting it to the trail goal."
        ),
    )
)

_add(
    SportProfile(
        id="ride",
        name="Cycling",
        families=("ride",),
        athlete_word="cyclist",
        session_words=_words(
            easy="easy spin",
            aerobic="endurance ride",
            long="long ride",
            tempo="tempo / sweet-spot ride",
            intervals="interval ride",
            hills="climbing repeats",
            skills="cadence / bike-handling drills",
        ),
        key_sessions=(
            "long endurance ride",
            "sweet-spot or threshold intervals",
            "VO2max intervals",
            "climbing repeats",
            "group or race-pace ride",
        ),
        intensity_measures=("power (FTP %) when available", "heart rate", "RPE", "cadence"),
        demands=(
            "aerobic endurance over hours in the saddle",
            "sustained power at threshold",
            "climbing",
            "fueling 60-90 g carbs/h on long days",
        ),
        planning_notes=(
            "Cycling tolerates more volume than running: long rides of 3-6 h are normal before "
            "long events.",
            "Only quote power targets if FTP is in the data; otherwise use heart rate or RPE.",
            "Indoor trainer sessions are good for structured intervals on weekdays.",
        ),
        terrain_examples="flat road, rolling route, sustained climb, indoor trainer",
        default_speed_kmh=25.0,
        climb_km_per_100m=1.5,
        long_session_cap_h=6.0,
        readiness_checks=(
            ReadinessCheck("longest_session", "ride", share=0.8, cap=6.0, label="long ride"),
            ReadinessCheck("weekly_climbing", "ride", share=1.0, label="climbing week"),
        ),
        specificity_markers=(
            (
                "ride_specificity",
                "Cycling specificity",
                "Sessions build the cycling the goal needs: endurance rides, sustained efforts "
                "and climbing as the event requires.",
            ),
        ),
        cross_training_rule=(
            "Running or other impact sessions added without a reason connecting them to the "
            "cycling goal."
        ),
    )
)

_add(
    SportProfile(
        id="swim",
        name="Swimming",
        families=("swim",),
        athlete_word="swimmer",
        session_words=_words(
            easy="easy swim",
            aerobic="aerobic swim",
            long="long swim",
            tempo="threshold swim",
            intervals="interval set",
            hills="pull / paddles set",
            skills="technique / drill swim",
        ),
        key_sessions=(
            "threshold sets (e.g. 100s on a short rest)",
            "aerobic endurance swim",
            "technique and drill work",
            "open-water practice for open-water events",
        ),
        intensity_measures=("pace per 100 m (CSS when known)", "RPE", "stroke rate"),
        demands=(
            "aerobic endurance",
            "technique and efficiency",
            "pacing",
            "sighting in open water",
        ),
        planning_notes=(
            "Write swims as sets (warm-up, drills, main set with distances and rest, cool-down).",
            "Technique work belongs in most sessions.",
            "Swimming is low impact, so frequency can be high when recovery allows.",
        ),
        terrain_examples="25 m pool, 50 m pool, open water",
        default_speed_kmh=3.0,
        long_session_cap_h=2.0,
        readiness_checks=(
            ReadinessCheck("longest_distance", "swim", share=1.0, cap=5.0, label="long swim"),
            ReadinessCheck("sport_frequency", "swim", floor=3.0, label="swims per week"),
        ),
        specificity_markers=(
            (
                "swim_specificity",
                "Swimming specificity",
                "Sessions are written as real swim sets that build endurance, technique and "
                "the pacing the goal needs.",
            ),
        ),
        cross_training_rule="Dryland or other sports added without a reason tied to the swim goal.",
    )
)

_add(
    SportProfile(
        id="triathlon",
        name="Triathlon",
        families=("swim", "ride", "run"),
        athlete_word="triathlete",
        session_words=_words(
            long="long ride or long run",
            hills="hill / climbing session",
            skills="swim technique session",
        ),
        key_sessions=(
            "long ride",
            "long run",
            "swim threshold sets",
            "brick (bike then run)",
            "race-pace efforts in each discipline",
        ),
        intensity_measures=("heart rate", "power on the bike", "pace", "RPE"),
        demands=(
            "endurance across three disciplines",
            "running off the bike",
            "pacing the whole race",
            "fueling on the bike",
        ),
        planning_notes=(
            "Balance swim, bike and run across the week and manage total fatigue.",
            "Use bricks (bike then run) when readiness supports.",
            "Weight time toward the athlete's weakest discipline and the longest leg.",
        ),
        terrain_examples="pool, open water, road bike, trainer, run route",
        default_speed_kmh=0.0,
        long_session_cap_h=5.0,
        readiness_checks=(
            ReadinessCheck("longest_session", "ride", share=0.9, cap=5.0, label="long ride"),
            ReadinessCheck("longest_session", "run", share=0.8, cap=2.75, label="long run"),
            ReadinessCheck("sport_frequency", "swim", floor=2.0, label="swims per week"),
        ),
        specificity_markers=(
            (
                "discipline_balance",
                "Discipline balance",
                "The plan balances swim, bike, and run appropriately for the triathlon goal "
                "instead of collapsing into one discipline.",
            ),
            (
                "triathlon_specificity",
                "Triathlon specificity",
                "The sessions reflect triathlon demands such as cross-discipline endurance, "
                "race-specific distribution, and sensible use of bricks when appropriate.",
            ),
        ),
        cross_training_rule=(
            "Non-swim/bike/run sessions included without a stated recovery or complementary "
            "rationale connecting them to triathlon performance."
        ),
        multisport_legs=("swim", "ride", "run"),
    )
)

_add(
    SportProfile(
        id="multisport",
        name="Multisport",
        families=("run", "ride"),
        athlete_word="multisport athlete",
        session_words=_words(),
        key_sessions=(
            "long session in each goal sport",
            "race-pace efforts",
            "transition practice",
        ),
        intensity_measures=("heart rate", "power when available", "pace", "RPE"),
        demands=("endurance in each discipline", "transitions", "pacing across legs"),
        planning_notes=(
            "Balance the goal's disciplines by their share of race time.",
            "Practise transitions (e.g. bike then run) when readiness supports.",
        ),
        terrain_examples="road, trail, trainer, pool as each leg requires",
        long_session_cap_h=5.0,
        specificity_markers=(
            (
                "discipline_balance",
                "Discipline balance",
                "Time is spread across the goal's disciplines in proportion to the event, "
                "instead of collapsing into one.",
            ),
        ),
        cross_training_rule="Sessions outside the goal's disciplines without a stated reason.",
    )
)

_add(
    SportProfile(
        id="hike",
        name="Hiking / mountaineering",
        families=("hike", "run"),
        athlete_word="hiker",
        session_words=_words(
            easy="easy walk or hike",
            aerobic="aerobic hike",
            long="long hike",
            hills="weighted climbing session",
            tempo="brisk uphill effort",
        ),
        key_sessions=(
            "long hike with climbing (with pack weight close to the trip's)",
            "stair or incline sessions",
            "leg and core strength",
        ),
        intensity_measures=("heart rate", "RPE", "vertical metres per hour"),
        demands=(
            "long days on your feet",
            "climbing with a pack",
            "descending",
            "altitude when relevant",
        ),
        planning_notes=(
            "Build back-to-back long days before multi-day trips.",
            "Add pack weight gradually.",
        ),
        terrain_examples="hilly trail, stairs, treadmill incline, mountain route",
        default_speed_kmh=4.0,
        climb_km_per_100m=1.0,
        long_session_cap_h=8.0,
        readiness_checks=(
            ReadinessCheck("longest_session", "hike", share=0.7, cap=8.0, label="long hike"),
            ReadinessCheck("weekly_climbing", "hike", share=1.0, label="climbing week"),
        ),
        specificity_markers=(
            (
                "hike_specificity",
                "Hiking specificity",
                "Sessions prepare for long days on foot with climbing and pack weight as the "
                "goal requires.",
            ),
        ),
        cross_training_rule="Sessions unrelated to time on foot or climbing without a stated reason.",
    )
)

_add(
    SportProfile(
        id="row",
        name="Rowing",
        families=("row",),
        athlete_word="rower",
        session_words=_words(
            easy="easy row",
            aerobic="steady-state row (UT2)",
            long="long steady row",
            tempo="threshold pieces",
            intervals="interval pieces",
            skills="technique row",
        ),
        key_sessions=("long steady state", "threshold pieces", "race-pace intervals", "technique"),
        intensity_measures=("split per 500 m", "heart rate", "stroke rate", "RPE"),
        demands=("aerobic power", "sustained threshold", "technique under fatigue"),
        planning_notes=("Prescribe stroke rate with intensity.",),
        terrain_examples="erg, single scull, crew boat",
        default_speed_kmh=12.0,
        long_session_cap_h=2.0,
        readiness_checks=(
            ReadinessCheck("sport_frequency", "row", floor=3.0, label="rows per week"),
        ),
        specificity_markers=(
            (
                "row_specificity",
                "Rowing specificity",
                "Sessions build the steady-state base and race-specific pieces the goal needs.",
            ),
        ),
    )
)

_add(
    SportProfile(
        id="ski",
        name="Cross-country skiing",
        families=("ski",),
        athlete_word="skier",
        session_words=_words(
            easy="easy ski",
            aerobic="distance ski",
            long="long ski",
            tempo="threshold ski",
            intervals="interval ski",
            hills="uphill intervals",
            skills="technique ski",
        ),
        key_sessions=("long distance ski", "uphill intervals", "threshold", "technique"),
        intensity_measures=("heart rate", "RPE"),
        demands=("whole-body aerobic endurance", "climbing", "technique"),
        planning_notes=(
            "Roller skiing, ski-walking with poles and running are good off-snow substitutes.",
        ),
        terrain_examples="groomed classic or skate track, roller-ski route, hilly trail with poles",
        default_speed_kmh=12.0,
        climb_km_per_100m=1.0,
        long_session_cap_h=4.0,
        readiness_checks=(
            ReadinessCheck("longest_session", "ski", share=0.7, cap=4.0, label="long ski"),
        ),
        specificity_markers=(
            (
                "ski_specificity",
                "Skiing specificity",
                "Sessions build the skiing (or close substitutes) the goal needs.",
            ),
        ),
    )
)

_add(
    SportProfile(
        id="generic",
        name="Endurance",
        families=(),
        athlete_word="athlete",
        session_words=_words(),
        key_sessions=(
            "one longer aerobic session",
            "one quality session when recovered",
            "strength",
        ),
        intensity_measures=("heart rate", "RPE"),
        demands=("aerobic fitness", "consistency", "staying healthy"),
        planning_notes=(
            "With no specific event, aim for consistent, enjoyable training: mostly easy, one "
            "longer session, some quality, and strength.",
        ),
        terrain_examples="whatever suits the athlete's sports",
        long_session_cap_h=3.0,
        specificity_markers=(
            (
                "goal_fit",
                "Goal fit",
                "Sessions match what the athlete said they want (sports, outcome and time "
                "budget), not a template for another sport.",
            ),
        ),
        cross_training_rule="",
    )
)

# Old --style values.
STYLE_ALIASES = {
    "trailrunning": "trail",
    "trail-running": "trail",
    "trail_running": "trail",
    "trailrun": "trail",
    "running": "run",
    "road": "run",
    "cycling": "ride",
    "bike": "ride",
    "tri": "triathlon",
    "triathlete": "triathlon",
    "swimming": "swim",
    "rowing": "row",
    "skiing": "ski",
    "hiking": "hike",
    "duathlon": "multisport",
}


def normalize_profile_id(value: Optional[str], default: str = "generic") -> str:
    v = (value or "").strip().lower()
    v = STYLE_ALIASES.get(v, v)
    return v if v in PROFILES else default


def get_profile(value: Optional[str]) -> SportProfile:
    return PROFILES[normalize_profile_id(value)]


def profile_for_families(families: Iterable[str], *, hint: str = "") -> str:
    """Pick the profile for a goal's sports (e.g. {"swim","ride","run"} -> triathlon)."""
    fams = {f for f in families if f}
    low = hint.lower()
    if {"swim", "ride", "run"} <= fams:
        return "triathlon"
    if len(fams - {"strength", "mobility"}) >= 2:
        if fams <= {"run", "hike"}:
            return "trail" if "trail" in low or "ultra" in low else "hike"
        return "multisport"
    only = next(iter(fams), "")
    if only == "run":
        trail_words = ("trail", "ultra", "sky", "mountain", "vert", "fell")
        return "trail" if any(w in low for w in trail_words) else "run"
    return {"ride": "ride", "swim": "swim", "row": "row", "ski": "ski", "hike": "hike"}.get(
        only, "generic"
    )


def sport_word(profile_id: str, session_type: str, sport: str = "") -> str:
    """Natural name for a session, e.g. ("ride", "long") -> "long ride"."""
    s = (sport or "").strip().lower()
    if s:
        fam = (
            s
            if s in FAMILY_WORDS
            else next((f for f, words in FAMILY_WORDS.items() if s in words), "")
        )
        single = {
            "run": "run",
            "ride": "ride",
            "swim": "swim",
            "row": "row",
            "ski": "ski",
            "hike": "hike",
            "paddle": "paddle",
        }
        if fam in single and session_type not in {"rest", "strength", "cross", "skills"}:
            prefix = {
                "easy": "Easy",
                "aerobic": "Aerobic",
                "long": "Long",
                "tempo": "Tempo",
                "intervals": "Interval",
                "hills": "Hill",
            }.get(session_type, "")
            if prefix:
                return f"{prefix} {single[fam]}"
        own = {
            "run": "run",
            "ride": "ride",
            "swim": "swim",
            "row": "row",
            "ski": "ski",
            "hike": "hike",
        }
        if fam in own:
            profile_id = own[fam]
    word = get_profile(profile_id).session_words.get(session_type, session_type)
    return word[:1].upper() + word[1:]
