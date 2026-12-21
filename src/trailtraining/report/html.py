"""`trailtraining report`: one self-contained HTML page with charts.

No external assets or scripts: charts are inline SVG, so the file works
offline and can be emailed or archived as-is.
"""

from __future__ import annotations

import html
from datetime import date, timedelta
from typing import Any, Optional

from trailtraining.analysis.render import feeling_label
from trailtraining.analysis.wellness import wellness_value
from trailtraining.metrics.training_load import build_atl_ctl_tsb_series
from trailtraining.nutrition.targets import fueling_one_liner
from trailtraining.util.dates import _as_date

ACCENT = "#2f7d6d"
ACCENT_2 = "#c2703d"
ACCENT_3 = "#5d6fb7"
MUTED = "#9aa3a8"


def _e(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def _ramp(v: Any) -> str:
    return f"{v:+d}%" if isinstance(v, int) and not isinstance(v, bool) else "\u2013"


def _fmt(v: Any, n: int = 1, suffix: str = "") -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{v:.{n}f}{suffix}"
    return "\u2013"


# --- SVG helpers -----------------------------------------------------------------


def _scale(values: list[float], lo: float, hi: float, top: float, bottom: float) -> list[float]:
    span = (hi - lo) or 1.0
    return [bottom - (v - lo) / span * (bottom - top) for v in values]


def bar_chart(labels: list[str], values: list[float], *, title: str, unit: str = "") -> str:
    w, h, pad_l, pad_b, pad_t = 640, 220, 40, 30, 16
    if not values:
        return ""
    vmax = max(max(values), 0.1)
    n = len(values)
    slot = (w - pad_l - 10) / n
    bars = []
    for i, (label, v) in enumerate(zip(labels, values, strict=True)):
        bh = (v / vmax) * (h - pad_b - pad_t)
        x = pad_l + i * slot + slot * 0.15
        y = h - pad_b - bh
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{slot * 0.7:.1f}" height="{bh:.1f}" rx="3" '
            f'fill="{ACCENT}"><title>{_e(label)}: {v:.1f}{_e(unit)}</title></rect>'
        )
        if i % max(1, n // 6) == 0 or i == n - 1:
            bars.append(
                f'<text x="{x + slot * 0.35:.1f}" y="{h - 10}" text-anchor="middle" class="ax">{_e(label[5:])}</text>'
            )
    grid = [
        f'<line x1="{pad_l}" x2="{w - 10}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
        f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" class="ax">{v:.0f}</text>'
        for v, y in ((vmax * f, h - pad_b - f * (h - pad_b - pad_t)) for f in (0, 0.5, 1))
    ]
    return (
        f'<figure><figcaption>{_e(title)}</figcaption><svg viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="{_e(title)}">{"".join(grid)}{"".join(bars)}</svg></figure>'
    )


def line_chart(
    dates: list[str],
    series: list[tuple[str, list[Optional[float]], str]],
    *,
    title: str,
    zero_line: bool = False,
    width: int = 640,
) -> str:
    w, h, pad_l, pad_b, pad_t = width, 240, 44, 48, 16
    all_vals = [v for _, vals, _ in series for v in vals if v is not None]
    if not dates or not all_vals:
        return ""
    lo, hi = min(all_vals), max(all_vals)
    if zero_line:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    n = len(dates)
    xs = [pad_l + i * (w - pad_l - 10) / max(1, n - 1) for i in range(n)]
    paths, legend = [], []
    for idx, (name, vals, color) in enumerate(series):
        ys = _scale([v if v is not None else lo for v in vals], lo, hi, pad_t, h - pad_b)
        pts = [f"{x:.1f},{y:.1f}" for x, y, v in zip(xs, ys, vals, strict=True) if v is not None]
        if pts:
            paths.append(
                f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
        legend.append(
            f'<g transform="translate({pad_l + idx * 140},{h - 4})"><rect width="10" height="3" y="-4" fill="{color}"/>'
            f'<text x="14" class="ax">{_e(name)}</text></g>'
        )
    grid = []
    for f in (0.0, 0.5, 1.0):
        v = lo + f * (hi - lo)
        y = (h - pad_b) - f * (h - pad_b - pad_t)
        grid.append(
            f'<line x1="{pad_l}" x2="{w - 10}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
            f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" class="ax">{v:.1f}</text>'
        )
    if zero_line and lo < 0 < hi:
        y0 = _scale([0.0], lo, hi, pad_t, h - pad_b)[0]
        grid.append(f'<line x1="{pad_l}" x2="{w - 10}" y1="{y0:.1f}" y2="{y0:.1f}" class="zero"/>')
    step = max(1, n // (6 if width >= 600 else 4))
    ticks = [
        f'<text x="{xs[i]:.1f}" y="{h - pad_b + 16}" text-anchor="middle" class="ax">{_e(dates[i][5:])}</text>'
        for i in range(step // 2, n, step)
    ]
    return (
        f'<figure><figcaption>{_e(title)}</figcaption><svg viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="{_e(title)}">{"".join(grid)}{"".join(ticks)}{"".join(paths)}{"".join(legend)}</svg></figure>'
    )


def stacked_share(share: Optional[dict[str, float]]) -> str:
    if not share:
        return '<p class="muted">Not enough heart-rate data for an intensity mix.</p>'
    colors = {"easy": ACCENT, "moderate": ACCENT_3, "hard": ACCENT_2}
    segs = "".join(
        f'<div style="width:{share[k] * 100:.1f}%;background:{colors[k]}" title="{k} {share[k] * 100:.0f}%"></div>'
        for k in ("easy", "moderate", "hard")
        if share.get(k)
    )
    legend = " · ".join(f"{k} {share[k] * 100:.0f}%" for k in ("easy", "moderate", "hard"))
    return f'<div class="stack">{segs}</div><p class="muted">{_e(legend)}</p>'


# --- page ------------------------------------------------------------------------


def _daily(
    combined: list[dict[str, Any]], key: str, start: date, end: date
) -> tuple[list[str], list[Optional[float]]]:
    by_date = {d: day for day in combined if (d := _as_date(day.get("date")))}
    dates, vals = [], []
    cur = start
    while cur <= end:
        dates.append(cur.isoformat())
        v = wellness_value(by_date.get(cur) or {}, key)
        vals.append(v / 3600.0 if v is not None and key == "sleepTimeSeconds" else v)
        cur += timedelta(days=1)
    return dates, vals


def build_report_html(
    status: dict[str, Any],
    combined: list[dict[str, Any]],
    *,
    forecast: Optional[dict[str, Any]] = None,
    nutrition: Optional[dict[str, Any]] = None,
    plan: Optional[dict[str, Any]] = None,
    title: str = "TrailTraining report",
) -> str:
    cur = status.get("current") or {}
    as_of = _as_date(status.get("as_of")) or date.today()
    weeks = status.get("weeks") or []

    series = [
        p
        for p in build_atl_ctl_tsb_series(combined)
        if p.date >= (as_of - timedelta(days=83)).isoformat()
    ]
    fitness_chart = line_chart(
        [p.date for p in series],
        [
            ("Fitness (CTL)", [p.ctl_load_h for p in series], ACCENT),
            ("Fatigue (ATL)", [p.atl_load_h for p in series], ACCENT_2),
            ("Form (TSB)", [p.tsb_load_h for p in series], ACCENT_3),
        ],
        title="Fitness, fatigue and form (last 12 weeks, effort-hours per day)",
        zero_line=True,
    )
    load_chart = bar_chart(
        [w["week_start"] for w in weeks],
        [float(w["load"]) for w in weeks],
        title="Weekly training load (effort-hours)",
        unit=" effort-h",
    )
    start = as_of - timedelta(days=55)
    wellness_charts = []
    for key, label, color in (
        ("restingHeartRate", "Resting heart rate (bpm)", ACCENT_2),
        ("sleepTimeSeconds", "Sleep (hours)", ACCENT_3),
        ("avgOvernightHrv", "HRV (ms)", ACCENT),
        ("weightKg", "Weight (kg)", MUTED),
    ):
        dates, vals = _daily(combined, key, start, as_of)
        if sum(1 for v in vals if v is not None) >= 5:
            wellness_charts.append(
                line_chart(dates, [(label, vals, color)], title=label + ", last 8 weeks", width=440)
            )

    fc = (forecast or {}).get("result") or {}
    readiness = fc.get("readiness") or {}
    risk = fc.get("overreach_risk") or {}
    well = cur.get("wellness") or {}

    tiles = [
        ("Readiness", f"{_fmt(readiness.get('score'), 0)}", _e(readiness.get("status", ""))),
        ("Overreach risk", f"{_fmt(risk.get('score'), 0)}", _e(risk.get("level", ""))),
        ("Form", _fmt(cur.get("form_tsb"), 2), _e(cur.get("form") or "")),
        (
            "Last 7 days",
            f"{_fmt(cur.get('load_7d'))}",
            f"effort-h · avg {_fmt(cur.get('load_28d_weekly_avg'))}/wk",
        ),
        (
            "Feeling",
            _e(feeling_label(well.get("subjective_strain_3d")) or "\u2013"),
            "self-rated, 3 days",
        ),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="k">{_e(k)}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
        for k, v, s in tiles
    )

    flags = status.get("flags") or []
    flags_html = (
        "".join(
            f'<li class="{_e(f["level"])}">{"⚠️" if f["level"] == "warn" else "•"} {_e(f["message"])}</li>'
            for f in flags
        )
        if flags
        else "<li>Nothing unusual in your recent training.</li>"
    )

    adherence_html = ""
    adh = status.get("adherence")
    if adh:
        s = adh["summary"]
        rows = "".join(
            f"<tr><td>{_e(d['date'])}</td><td>{_e(d['planned_session'])}</td><td>{d['planned_minutes']}</td>"
            f"<td>{d['actual_minutes']}</td><td class='st-{_e(d['status'])}'>{_e(d['status'])}</td></tr>"
            for d in adh["days"][-14:]
        )
        adherence_html = (
            f"<section><h2>Plan vs actual</h2><p>{s['sessions_done']} of {s['sessions_planned']} sessions done"
            f" · key sessions {s['key_sessions_done']}/{s['key_sessions_planned']}"
            + (f" · {s['volume_pct']}% of planned time" if s["volume_pct"] is not None else "")
            + "</p><table><tr><th>Date</th><th>Planned</th><th>Plan min</th><th>Actual min</th><th>Status</th></tr>"
            + rows
            + "</table></section>"
        )

    upcoming_html = ""
    fuel_by_date = {d["date"]: d for d in (nutrition or {}).get("days") or []}
    plan_days = [
        d
        for d in ((plan or {}).get("plan") or {}).get("days") or []
        if isinstance(d, dict) and str(d.get("date"))[:10] >= date.today().isoformat()
    ]
    if plan_days:
        rows = "".join(
            f"<tr><td>{_e(str(d.get('date'))[:10])}</td><td>{_e(d.get('title'))}</td>"
            f"<td>{_e(d.get('duration_minutes'))}</td>"
            f"<td>{_e(fueling_one_liner(fuel_by_date[str(d.get('date'))[:10]]) if str(d.get('date'))[:10] in fuel_by_date else '')}</td></tr>"
            for d in plan_days[:14]
        )
        upcoming_html = (
            "<section><h2>Coming up</h2><table><tr><th>Date</th><th>Session</th><th>Min</th><th>Fuel</th></tr>"
            + rows
            + "</table></section>"
        )

    race_html = ""
    race = status.get("race")
    if race:
        checks = "".join(
            f'<li>{"✅" if c["status"] == "on_track" else "⚠️" if c["status"] == "behind" else "•"} {_e(c["message"])}</li>'
            for c in race.get("checks") or []
        )
        race_html = (
            f"<section><h2>{_e(race.get('name') or 'Race')} · {_e(race['race_date'])}</h2><p>{race['weeks_to_race']} weeks away · "
            f"{_e(race['phase'])} phase</p><ul>{checks}</ul></section>"
        )

    week_rows = "".join(
        f"<tr><td>{_e(w['week_start'])}</td><td>{w['load']:.1f}</td><td>{w['hours']:.1f}</td>"
        f"<td>{w['distance_km']:.0f}</td><td>{w['elevation_m']}</td><td>{w['hard_sessions']}</td>"
        f"<td>{w['longest_min']}</td><td>{'so far' if w.get('in_progress') else _ramp(w.get('ramp_pct'))}</td></tr>"
        for w in weeks[-8:]
    )
    dist = cur.get("intensity_28d") or {}

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)}</title>
<style>
:root{{--bg:#fafaf7;--fg:#1d2326;--card:#fff;--line:#e3e6e4;--muted:{MUTED}}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151a1c;--fg:#e8ecea;--card:#1e2427;--line:#2e3639;--muted:#8a9599}}}}
*{{box-sizing:border-box}}body{{margin:0;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--fg)}}
main{{max-width:980px;margin:0 auto;padding:28px 20px 60px}}h1{{font-size:24px;margin:0 0 4px}}h2{{font-size:17px;margin:0 0 10px}}
.muted{{color:var(--muted)}}section,figure{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:16px 0}}
figure{{margin:16px 0}}figcaption{{font-weight:600;margin-bottom:6px}}svg{{width:100%;height:auto}}
.ax{{font-size:11px;fill:var(--muted)}}.grid{{stroke:var(--line)}}.zero{{stroke:var(--muted);stroke-dasharray:3 3}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}}
.tile{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px}}.tile .k{{color:var(--muted);font-size:13px}}
.tile .v{{font-size:26px;font-weight:650}}.tile .s{{font-size:13px;color:var(--muted)}}
table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}}
ul{{padding-left:4px;list-style:none;margin:0}}li{{margin:6px 0}}.stack{{display:flex;height:14px;border-radius:7px;overflow:hidden}}
.st-done,.st-rest{{color:{ACCENT}}}.st-missed{{color:{ACCENT_2}}}.st-partial,.st-extra{{color:{ACCENT_3}}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:0 16px}}
</style></head><body><main>
<h1>{_e(title)}</h1>
<p class="muted">Data through {_e(status.get("as_of"))} · generated {_e(status.get("today"))} · load in effort-hours (1.0 = one hour of easy aerobic effort)</p>
<div class="tiles">{tiles_html}</div>
<section><h2>Flags</h2><ul>{flags_html}</ul></section>
{fitness_chart}
{load_chart}
<section><h2>Intensity mix, last 4 weeks</h2>{stacked_share(dist.get("share_of_known"))}</section>
{race_html}
{upcoming_html}
{adherence_html}
<section><h2>Last 8 weeks</h2><table><tr><th>Week of</th><th>Load</th><th>Hours</th><th>Km</th><th>Climb m</th><th>Hard</th><th>Longest min</th><th>Ramp %</th></tr>{week_rows}</table></section>
<div class="grid2">{"".join(wellness_charts)}</div>
<p class="muted">Generated locally by TrailTraining. Guidance only; not medical advice.</p>
</main></body></html>
"""
