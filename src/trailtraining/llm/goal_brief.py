"""The "## Goal brief" prompt section, built in code from the structured goals.

It tells the coach what the athlete is training for (sports, event, date, legs,
climbing, target, time budget), where they are in the season (phase, other
events and how to treat them), what the event demands, and how their recent
training compares with that.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Optional

from trailtraining import sports
from trailtraining.goal import Goal, GoalSet
from trailtraining.util.dates import _as_date

PHASE_TEXT = {
    "taper": "TAPER - cut volume ~20-50%, keep short sharp efforts, arrive fresh",
    "peak": "PEAK - event-specific sessions, cap volume, rehearse pacing and fueling",
    "build": "BUILD - progressive load, event-specific sessions becoming more frequent",
    "base": "BASE - aerobic foundation and consistency; event-specific intensity comes later",
}


def _phase(days: int) -> str:
    weeks = days // 7
    if weeks <= 2:
        return "taper"
    if weeks <= 6:
        return "peak"
    if weeks <= 12:
        return "build"
    return "base"


def sport_mix(
    combined: list[dict[str, Any]], *, today: date, days: int = 28
) -> list[tuple[str, float]]:
    """(family, hours per week) over the last ``days`` days, biggest first."""
    start = today - timedelta(days=days - 1)
    hours: dict[str, float] = {}
    for day in combined:
        d = _as_date(day.get("date"))
        if d is None or not (start <= d <= today):
            continue
        for a in day.get("activities") or []:
            if not isinstance(a, dict):
                continue
            fam = sports.activity_family(a)
            hours[fam] = hours.get(fam, 0.0) + float(a.get("moving_time") or 0) / 3600.0
    weeks = days / 7.0
    return sorted(((f, h / weeks) for f, h in hours.items()), key=lambda x: -x[1])


def _event_line(goal: Goal, today: date) -> str:
    e = goal.event
    bits = [e.kind]
    if e.date:
        days = goal.days_to_event(today)
        bits.append(f"on {e.date}{' (approximate)' if e.approximate_date else ''}")
        if days is not None:
            bits.append(f"{days} days away" if days >= 0 else "already past")
    if e.legs:
        bits.append(
            "legs: "
            + " -> ".join(
                f"{leg.sport} {leg.distance_km:g} km" if leg.distance_km else leg.sport
                for leg in e.legs
            )
        )
    elif e.distance_km:
        bits.append(f"{e.distance_km:g} km")
    if e.elevation_m:
        bits.append(f"{e.elevation_m:g} m climbing")
    return ", ".join(bits)


def _other_event_advice(goal: Goal, main: Optional[Goal], today: date, plan_days: int = 7) -> str:
    days = goal.days_to_event(today)
    when = f"{goal.event.date} ({days} days away)" if days is not None else "no date"
    if main is None or main.event.as_date() is None or goal.event.as_date() is None:
        relation = ""
    elif goal.event.as_date() <= main.event.as_date():  # type: ignore[operator]
        relation = " before the main goal"
    else:
        relation = " after the main goal"
    advice = {
        "A": "also a priority: peak for it too and leave 2+ weeks of recovery-build before the next",
        "B": "tune-up: 2-3 easier days before, race it, 1-3 easy days after; don't taper fully",
        "C": "train through it: treat it as a hard session in a normal week",
    }[goal.priority]
    if days is not None and 0 <= days < plan_days:
        advice += f"; it falls inside this plan (day {days + 1}): schedule it as that day's session"
    same_sport = main is not None and set(goal.sports) & set(main.sports)
    if main is not None and not same_sport and goal.sports:
        advice += "; it's a different sport, so keep it from stealing main-goal sessions"
    return f"[{goal.priority}] {goal.title()} - {when}{relation}: {advice}"


def goal_brief_lines(
    goals: GoalSet,
    *,
    combined: Optional[list[dict[str, Any]]] = None,
    today: Optional[date] = None,
    plan_days: int = 7,
) -> list[str]:
    today = today or date.today()
    lines = ["## Goal brief (authoritative: plan for this)"]
    main = goals.main(today)
    if main is None:
        past = goals.past(today)
        if past:
            lines.append(
                f"The athlete's last goal ({past[-1].title()}, {past[-1].event.date}) is over and no "
                "new goal is set. Plan balanced recovery-then-maintenance training for the sports "
                "they do, and suggest setting a new goal (`trailtraining goal set`)."
            )
        else:
            lines.append(
                "No goal set. Plan balanced, sustainable training for the sports the athlete "
                "actually does, and suggest setting a goal (`trailtraining goal set`)."
            )
        if combined:
            lines += _mix_lines(combined, today, None)
        lines.append("")
        return lines

    profile = main.sport_profile
    lines.append(f"Main goal: [{main.priority}] {main.summary()}")
    if main.text and main.text != main.summary():
        lines.append(f'In the athlete\'s words: "{main.text}"')
    lines.append(
        f"Sports: {', '.join(main.sports) or 'not specified'} (coach profile: {profile.name})"
    )
    if main.event.kind == "general":
        lines.append("Event: none - general fitness; no taper or peak.")
    else:
        lines.append(f"Event: {_event_line(main, today)}")
        days = main.days_to_event(today)
        if days is not None and days >= 0:
            phase = _phase(days)
            lines.append(f"Training phase: {PHASE_TEXT[phase]}")
            if main.event.tentative:
                lines.append(
                    "The date is tentative (not signed up yet): use it for the overall phase, "
                    "but don't schedule a taper or race day around the exact date."
                )
            if days < plan_days:
                lines.append(
                    f"The event falls inside this {plan_days}-day plan (day {days + 1}): plan the "
                    "event day itself and easy recovery days after it."
                )
    if main.focus:
        lines.append(f"Success means: {main.focus}")
    if main.event.target_time:
        lines.append(f"Target: {main.event.target_time}")
    budget = []
    if main.weekly_hours:
        budget.append(f"~{main.weekly_hours:g} h/week")
    if main.days_per_week:
        budget.append(f"{main.days_per_week} training days/week")
    if budget:
        lines.append(f"Time budget: {', '.join(budget)} (stay within it)")
    if main.experience:
        lines.append(f"Experience: {main.experience}")
    if main.notes:
        lines.append(f"Athlete notes: {main.notes}")
    lines.append(f"What the event demands: {', '.join(profile.demands)}")

    if combined and main.event.as_date() is not None:
        from trailtraining.analysis.race import estimate_event_hours, race_info

        race = race_info(main, today=today)
        if race:
            hours, source = estimate_event_hours(race, combined)
            if hours:
                lines.append(f"Expected event duration: ~{hours:g} h ({source})")

    if combined:
        lines += _mix_lines(combined, today, main)

    others = [g for g in goals.upcoming(today) if g is not main]
    if others:
        lines.append("Other goals and events (season plan):")
        lines.extend(f"- {_other_event_advice(g, main, today, plan_days)}" for g in others)
    lines.append("")
    return lines


def _mix_lines(combined: list[dict[str, Any]], today: date, main: Optional[Goal]) -> list[str]:
    mix = sport_mix(combined, today=today)
    total = sum(h for _, h in mix)
    if total <= 0:
        return ["Recent sport mix: no activities in the last 4 weeks."]
    parts = [f"{fam} {h:.1f} h/week ({100 * h / total:.0f}%)" for fam, h in mix[:5]]
    out = [f"Recent sport mix (last 4 weeks, {total:.1f} h/week): {', '.join(parts)}"]
    if main is not None and main.sports:
        fams = set(main.sports)
        if "run" in fams:
            fams.add("hike")
        goal_h = sum(h for f, h in mix if f in fams)
        share = 100 * goal_h / total
        out.append(f"Share in the goal's sports: {share:.0f}%")
        if share < 50:
            out.append(
                "Most recent training is in other sports: build goal-sport volume gradually "
                "(they share aerobic fitness, but not the sport-specific load)."
            )
    return out
