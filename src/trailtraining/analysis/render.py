"""Plain-text rendering of the status report for the terminal."""

from __future__ import annotations

from typing import Any, Optional


def _f(v: Any, n: int = 1, suffix: str = "") -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{v:.{n}f}{suffix}"
    return "n/a"


def feeling_label(strain: Optional[float]) -> Optional[str]:
    if strain is None:
        return None
    if strain < 0.2:
        return "good"
    if strain < 0.45:
        return "average"
    if strain < 0.67:
        return "below par"
    return "poor"


def _signed(v: Any, n: int = 2) -> str:
    if isinstance(v, (int, float)):
        return f"{v:+.{n}f}"
    return "n/a"


def render_status_text(report: dict[str, Any], *, weeks: int = 8) -> str:
    cur = report.get("current") or {}
    lines: list[str] = []
    lines.append(
        f"Training status - data through {report.get('as_of')} (today {report.get('today')})"
    )
    lines.append("")

    lines.append("Now")
    form = cur.get("form")
    lines.append(
        f"  Fitness {_f(cur.get('fitness_ctl'), 2)} · Fatigue {_f(cur.get('fatigue_atl'), 2)} · "
        f"Form {_signed(cur.get('form_tsb'))}" + (f" -> {form}" if form else "")
    )
    lines.append(
        f"  Last 7 days: {_f(cur.get('load_7d'))} effort-h over {_f(cur.get('hours_7d'))} h, "
        f"{cur.get('hard_sessions_7d', 0)} hard session(s), {cur.get('elevation_7d_m', 0)} m climbing "
        f"(4-week average {_f(cur.get('load_28d_weekly_avg'))}/week"
        + (
            f", ratio {_f(cur.get('acute_chronic_ratio'), 2)})"
            if cur.get("acute_chronic_ratio") is not None
            else ")"
        )
    )
    dist = cur.get("intensity_28d") or {}
    share = dist.get("share_of_known")
    if share:
        cov = dist.get("heart_rate_coverage")
        lines.append(
            f"  Intensity (4 weeks): {share['easy'] * 100:.0f}% easy · "
            f"{share['moderate'] * 100:.0f}% moderate · {share['hard'] * 100:.0f}% hard"
            + (f" (heart rate on {cov * 100:.0f}% of time)" if cov is not None else "")
        )
    cons = cur.get("consistency") or {}
    lines.append(
        f"  Consistency: {cons.get('weeks_with_3plus_sessions_of_last_8', 0)} of the last 8 weeks "
        f"with 3+ sessions (current streak {cons.get('streak_weeks', 0)}"
        f"{'+' if cons.get('streak_reaches_window') else ''} weeks)"
    )
    well = cur.get("wellness") or {}
    parts = []
    if well.get("sleep_7d_h") is not None:
        parts.append(
            f"sleep {_f(well['sleep_7d_h'])} h"
            + (f" (usual {_f(well['sleep_baseline_h'])})" if well.get("sleep_baseline_h") else "")
        )
    if well.get("resting_hr_7d") is not None:
        parts.append(
            f"resting HR {_f(well['resting_hr_7d'], 0)}"
            + (
                f" (usual {_f(well['resting_hr_baseline'], 0)})"
                if well.get("resting_hr_baseline")
                else ""
            )
        )
    if well.get("weight_kg") is not None:
        change = well.get("weight_change_4w_pct")
        parts.append(
            f"weight {_f(well['weight_kg'])} kg"
            + (f" ({change:+.1f}% in 4 weeks)" if isinstance(change, (int, float)) else "")
        )
    feeling = feeling_label(well.get("subjective_strain_3d"))
    if feeling:
        parts.append(f"feeling {feeling}")
    if parts:
        lines.append("  Wellness: " + " · ".join(parts))
    lines.append("")

    rows = (report.get("weeks") or [])[-weeks:]
    if rows:
        pattern = report.get("pattern")
        if pattern:
            lines.append(
                f"Typical hard week: {pattern['hard_week_hours']:g} h, "
                f"{pattern['hard_week_km']:g} km, {pattern['hard_week_climb_m']} m climbing"
                + (f" · cycle {pattern['cycle']} (hard:easy)" if pattern.get("cycle") else "")
            )
        lines.append(f"Last {len(rows)} weeks")
        lines.append("  Week of      Load  Hours    Km  Climb  Hard  Longest  Ramp")
        for w in rows:
            ramp = w.get("ramp_pct")
            lines.append(
                f"  {w['week_start']}  {w['load']:>5.1f}  {w['hours']:>5.1f}  {w['distance_km']:>4.0f}"
                f"  {w['elevation_m']:>5}  {w['hard_sessions']:>4}  {w['longest_min']:>5} min"
                f"  {(f'{ramp:+d}%' if isinstance(ramp, int) else 'so far' if w.get('in_progress') else '  -'):>6}"
            )
        lines.append("")

    adh = report.get("adherence")
    if adh:
        s = adh["summary"]
        lines.append(f"Plan ({adh.get('plan_file')}, started {adh.get('plan_start')})")
        if s["sessions_planned"]:
            lines.append(
                f"  {s['sessions_done']} of {s['sessions_planned']} sessions done"
                + (f", {s['sessions_partial']} partial" if s["sessions_partial"] else "")
                + (
                    f" · key sessions {s['key_sessions_done']}/{s['key_sessions_planned']}"
                    if s["key_sessions_planned"]
                    else ""
                )
                + (f" · {s['volume_pct']}% of planned time" if s["volume_pct"] is not None else "")
            )
        else:
            lines.append("  No planned sessions have happened yet.")
        missed = [d for d in adh["days"] if d["status"] == "missed"]
        for d in missed[-3:]:
            lines.append(
                f"  Missed: {d['date']} {d['planned_session']} ({d['planned_minutes']} min planned)"
            )
        if s["rest_days_trained"]:
            lines.append(f"  Trained on {s['rest_days_trained']} planned rest day(s)")
        upcoming = adh.get("upcoming") or []
        if upcoming:
            nxt = " · ".join(
                f"{u['date']} {u['session_type']} {u['duration_minutes']} min" for u in upcoming[:3]
            )
            lines.append(f"  Next: {nxt}")
        lines.append("")

    race = report.get("race")
    if race:
        extra = []
        if race.get("distance_km"):
            extra.append(f"{race['distance_km']:g} km")
        if race.get("elevation_m"):
            extra.append(f"{race['elevation_m']:.0f} m climbing")
        name = race.get("name") or "Race"
        lines.append(
            f"{name} {race['race_date']}"
            + (f" ({', '.join(extra)})" if extra and not race.get("legs") else "")
            + f": {race['weeks_to_race']} weeks away, {race['phase']} phase"
        )
        if race.get("expected_hours"):
            lines.append(
                f"  Expected duration: ~{race['expected_hours']:g} h ({race.get('expected_hours_source')})"
            )
        if race.get("current_estimate_hours"):
            lines.append(
                f"  Recent training paces suggest: ~{race['current_estimate_hours']:g} h "
                "(rough; training is slower than racing)"
            )
        icons = {"on_track": "✅", "behind": "⚠️ ", "info": "•"}
        for c in race.get("checks") or []:
            lines.append(f"  {icons.get(c['status'], '•')} {c['message']}")
        for ev in race.get("other_events") or []:
            lines.append(
                f"  • Also: [{ev['priority']}] {ev['name']} on {ev['date']} ({ev['days_away']} days)"
            )
        lines.append("")

    flags = report.get("flags") or []
    if flags:
        lines.append("Flags")
        for fl in flags:
            lines.append(f"  {'⚠️ ' if fl['level'] == 'warn' else '• '} {fl['message']}")
    else:
        lines.append("No flags: nothing unusual in your recent training.")
    return "\n".join(lines)


def status_prompt_section(report: dict[str, Any]) -> list[str]:
    """Compact, authoritative summary for AI prompts."""
    import json

    compact = {
        "as_of": report.get("as_of"),
        "unit": report.get("unit"),
        "current": report.get("current"),
        "last_4_weeks": (report.get("weeks") or [])[-4:],
        "flags": report.get("flags"),
        "adherence": (report.get("adherence") or {}).get("summary"),
        "missed_or_partial": [
            d
            for d in ((report.get("adherence") or {}).get("days") or [])
            if d.get("status") in {"missed", "partial", "extra"}
        ][-5:],
        "race": report.get("race"),
    }
    return [
        "## Training status (computed in code; authoritative, do not recompute)",
        json.dumps(compact, ensure_ascii=False, separators=(",", ":")),
        "",
    ]
