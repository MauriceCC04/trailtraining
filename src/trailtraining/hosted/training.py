"""Reading and writing one person's training data. Every query names the person."""

from __future__ import annotations

from datetime import date
from typing import Any, Optional
from uuid import UUID

from psycopg.types.json import Jsonb

from trailtraining.hosted.db import Conn

RIDGE_WEEKS = 26

_ACTIVITY_COLUMNS = (
    "id",
    "name",
    "sport_type",
    "start_date",
    "start_date_local",
    "distance",
    "moving_time",
    "elapsed_time",
    "total_elevation_gain",
    "average_heartrate",
    "max_heartrate",
    "source",
    "device_name",
    "hr_histogram",
)
_WELLNESS_KEYS = {
    "sleepTimeSeconds": "sleep_seconds",
    "restingHeartRate": "resting_hr",
    "avgOvernightHrv": "hrv",
}


def _known(value: Any) -> Any:
    """The files use -1 for "no value"."""
    return value if isinstance(value, (int, float)) and value > 0 else None


def save_sync(
    conn: Conn,
    user_id: UUID,
    *,
    activities: list[dict[str, Any]],
    wellness: list[dict[str, Any]],
    from_strava: int,
) -> None:
    """Replace what is stored with what Intervals.icu has now, including deletions there."""
    conn.execute("DELETE FROM activities WHERE user_id = %s", (user_id,))
    conn.execute("DELETE FROM wellness_days WHERE user_id = %s", (user_id,))
    names = ", ".join(_ACTIVITY_COLUMNS)
    values = ", ".join(f"%({c})s" for c in _ACTIVITY_COLUMNS)
    rows = []
    for a in activities:
        row: dict[str, Any] = {c: a.get(c) for c in _ACTIVITY_COLUMNS}
        row["id"] = str(a["id"])
        for key in ("moving_time", "elapsed_time"):
            row[key] = round(row[key]) if row[key] is not None else None
        if "hr_histogram" in a:  # {} means "asked, and there is none"
            row["hr_histogram"] = Jsonb(a["hr_histogram"])
        rows.append({**row, "user_id": user_id})
    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO activities (user_id, {names}) VALUES (%(user_id)s, {values})", rows
        )
        cur.executemany(
            "INSERT INTO wellness_days (user_id, day, sleep_seconds, resting_hr, hrv, extra) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            [
                (
                    user_id,
                    w["calendarDate"],
                    *(_known(w.get(k)) for k in _WELLNESS_KEYS),
                    Jsonb(
                        {
                            k: v
                            for k, v in w.items()
                            if k != "calendarDate" and k not in _WELLNESS_KEYS
                        }
                    ),
                )
                for w in wellness
            ],
        )
    conn.execute(
        "UPDATE intervals_connections SET last_synced_at = now(), from_strava = %s "
        "WHERE user_id = %s",
        (from_strava, user_id),
    )


def load_activities(conn: Conn, user_id: UUID) -> list[dict[str, Any]]:
    """In the shape the pipeline writes to intervals_activities.json."""
    out = []
    for row in conn.execute(
        f"SELECT {', '.join(_ACTIVITY_COLUMNS)} FROM activities WHERE user_id = %s "
        "ORDER BY start_date_local",
        (user_id,),
    ):
        row["start_date_local"] = row["start_date_local"].isoformat()
        row["type"] = row["sport_type"]
        if row["hr_histogram"] is None:
            del row["hr_histogram"]  # not fetched yet
        out.append(row)
    return out


def load_wellness(conn: Conn, user_id: UUID) -> list[dict[str, Any]]:
    """In the shape the pipeline writes to filtered_sleep.json."""
    return [
        {
            "calendarDate": r["day"].isoformat(),
            **{k: -1 if r[c] is None else r[c] for k, c in _WELLNESS_KEYS.items()},
            **r["extra"],
        }
        for r in conn.execute(
            "SELECT day, sleep_seconds, resting_hr, hrv, extra FROM wellness_days "
            "WHERE user_id = %s ORDER BY day",
            (user_id,),
        )
    ]


def weekly_hours(conn: Conn, user_id: UUID, today: date) -> list[dict[str, Any]]:
    """Hours per finished week, from the first week with data, at most RIDGE_WEEKS."""
    rows = conn.execute(
        """
        WITH finished AS (
            SELECT date_trunc('week', start_date_local)::date AS week,
                   sum(moving_time) / 3600.0 AS hours
            FROM activities
            WHERE user_id = %(user)s
              AND start_date_local < date_trunc('week', %(today)s::date)
              AND start_date_local >= date_trunc('week', %(today)s::date) - %(weeks)s * interval '7 days'
            GROUP BY 1
        )
        SELECT w::date AS week, round(coalesce(f.hours, 0), 1) AS hours
        FROM generate_series(
                 (SELECT min(week) FROM finished),
                 date_trunc('week', %(today)s::date) - interval '7 days',
                 interval '7 days'
             ) AS w
        LEFT JOIN finished f ON f.week = w::date
        ORDER BY 1
        """,
        {"user": user_id, "today": today, "weeks": RIDGE_WEEKS},
    )
    return [{"label": f"{r['week'].day} {r['week']:%B}", "hours": float(r["hours"])} for r in rows]


def overview(conn: Conn, user_id: UUID) -> dict[str, Any]:
    row = conn.execute(
        """
        SELECT count(*) AS activities,
               max(start_date_local)::date AS last_activity,
               array_agg(DISTINCT source) FILTER (WHERE source IS NOT NULL) AS sources,
               (SELECT count(*) FROM wellness_days
                 WHERE user_id = %(user)s AND sleep_seconds IS NOT NULL) AS nights
        FROM activities WHERE user_id = %(user)s
        """,
        {"user": user_id},
    ).fetchone()
    assert row is not None
    return row


# --- plans ----------------------------------------------------------------------


def save_plan(conn: Conn, user_id: UUID, plan: dict[str, Any], evaluation: dict[str, Any]) -> None:
    conn.execute(
        "INSERT INTO plans (user_id, plan, evaluation) VALUES (%s, %s, %s)",
        (user_id, Jsonb(plan), Jsonb(evaluation)),
    )


def latest_plan(conn: Conn, user_id: UUID) -> Optional[dict[str, Any]]:
    return conn.execute(
        "SELECT plan, evaluation, created_at FROM plans WHERE user_id = %s "
        "ORDER BY created_at DESC LIMIT 1",
        (user_id,),
    ).fetchone()


# --- chats ----------------------------------------------------------------------


def list_chats(conn: Conn, user_id: UUID) -> list[dict[str, Any]]:
    return conn.execute(
        "SELECT id, title FROM chats WHERE user_id = %s ORDER BY updated_at DESC LIMIT 200",
        (user_id,),
    ).fetchall()


def load_messages(conn: Conn, user_id: UUID, chat_id: UUID) -> Optional[list[dict[str, Any]]]:
    if not conn.execute(
        "SELECT 1 FROM chats WHERE id = %s AND user_id = %s", (chat_id, user_id)
    ).fetchone():
        return None
    return conn.execute(
        "SELECT role, content, lookups FROM chat_messages WHERE chat_id = %s ORDER BY id",
        (chat_id,),
    ).fetchall()


def save_answer(
    conn: Conn,
    user_id: UUID,
    chat_id: Optional[UUID],
    *,
    question: str,
    answer: str,
    lookups: list[str],
) -> UUID:
    row = None
    if chat_id is not None:
        row = conn.execute(
            "UPDATE chats SET updated_at = now() WHERE id = %s AND user_id = %s RETURNING id",
            (chat_id, user_id),
        ).fetchone()
    if row is None:  # a new chat, or one deleted while the answer was being written
        row = conn.execute(
            "INSERT INTO chats (user_id, title) VALUES (%s, %s) RETURNING id",
            (user_id, " ".join(question.split())[:70]),
        ).fetchone()
    assert row is not None
    for role, content, checked in (("user", question, []), ("assistant", answer, lookups)):
        conn.execute(
            "INSERT INTO chat_messages (chat_id, role, content, lookups) VALUES (%s, %s, %s, %s)",
            (row["id"], role, content, Jsonb(checked)),
        )
    return UUID(str(row["id"]))


def delete_chat(conn: Conn, user_id: UUID, chat_id: UUID) -> None:
    conn.execute("DELETE FROM chats WHERE id = %s AND user_id = %s", (chat_id, user_id))
