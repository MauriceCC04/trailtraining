"""The spending cap: per person and for the whole app, per calendar month (UTC).

Money is held before any AI call and settled afterwards. The hold is what the worker may
spend at most (see `budget.py`), so several requests at once can't pass the cap together,
and a crash leaves the full hold counted.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_UP, Decimal
from uuid import UUID

from trailtraining.hosted.db import Conn
from trailtraining.hosted.settings import HostedSettings
from trailtraining.util.errors import TrailTrainingError

_LOCK = 7_301_945
_CENT_FRACTION = Decimal("0.000001")
# Below this no useful call fits, so say so instead of starting.
MIN_HOLD = Decimal("0.10")


class SpendingCapReached(TrailTrainingError):
    pass


@dataclass(frozen=True)
class Hold:
    id: UUID
    usd: Decimal


def _month_total(conn: Conn, user_id: UUID | None = None) -> Decimal:
    person = "AND user_id = %(user)s" if user_id else ""
    row = conn.execute(
        "SELECT coalesce(sum(coalesce(spent_usd, held_usd)), 0) AS usd FROM ai_spend "
        f"WHERE created_at >= date_trunc('month', now()) {person}",
        {"user": user_id},
    ).fetchone()
    return Decimal(row["usd"]) if row else Decimal(0)


def spent_this_month(conn: Conn, user_id: UUID) -> Decimal:
    return _month_total(conn, user_id)


def hold(conn: Conn, settings: HostedSettings, user_id: UUID, kind: str, wanted: Decimal) -> Hold:
    """Set money aside, or raise. Call inside a transaction."""
    conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK,))
    person_left = settings.person_monthly_usd - _month_total(conn, user_id)
    app_left = settings.app_monthly_usd - _month_total(conn)
    needed = min(MIN_HOLD, wanted)
    if person_left < needed:
        raise SpendingCapReached(
            message=f"You've reached this month's AI limit of ${settings.person_monthly_usd:.2f}.",
            hint="It starts again on the 1st. Your plan and data stay available.",
        )
    if app_left < needed:
        raise SpendingCapReached(
            message="The app has reached its AI limit for this month.",
            hint="It starts again on the 1st. Your plan and data stay available.",
        )
    usd = min(wanted, person_left, app_left).quantize(_CENT_FRACTION)
    row = conn.execute(
        "INSERT INTO ai_spend (user_id, kind, held_usd) VALUES (%s, %s, %s) RETURNING id",
        (user_id, kind, usd),
    ).fetchone()
    assert row is not None
    return Hold(row["id"], usd)


def settle(conn: Conn, held: Hold, spent: Decimal) -> None:
    conn.execute(
        "UPDATE ai_spend SET spent_usd = %s WHERE id = %s",
        (spent.quantize(_CENT_FRACTION, rounding=ROUND_UP), held.id),
    )
