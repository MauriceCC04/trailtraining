"""Postgres: one connection pool, and plain .sql migrations applied in order."""

from __future__ import annotations

import logging
from importlib import resources
from typing import Any

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

Row = dict[str, Any]
Conn = Connection[Row]
Pool = ConnectionPool[Conn]

_MIGRATION_LOCK = 7_301_944  # any fixed number; two starting servers take turns


def open_pool(database_url: str, *, max_size: int) -> Pool:
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=max_size,
        kwargs={"row_factory": dict_row, "options": "-c statement_timeout=30000 -c timezone=UTC"},
        check=ConnectionPool.check_connection,
        open=True,
    )


def migrate(pool: Pool) -> list[str]:
    """Apply new migrations; returns their names."""
    folder = resources.files("trailtraining.hosted") / "migrations"
    files = sorted((f for f in folder.iterdir() if f.name.endswith(".sql")), key=lambda f: f.name)
    applied = []
    with pool.connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK,))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        done = {r["name"] for r in conn.execute("SELECT name FROM schema_migrations")}
        for f in files:
            if f.name in done:
                continue
            conn.execute(f.read_text(encoding="utf-8").encode())
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (f.name,))
            applied.append(f.name)
            log.info("Applied migration %s", f.name)
    return applied
