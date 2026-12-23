"""Accounts, sign-in sessions, attempt limits and deletion."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional
from uuid import UUID

from psycopg.errors import UniqueViolation

from trailtraining.hosted.db import Conn, Row
from trailtraining.hosted.security import (
    KeyRing,
    hash_password,
    new_token,
    password_matches,
    token_hash,
)
from trailtraining.util.errors import TrailTrainingError

CONSENT_VERSION = "2026-12-23"
SESSION_DAYS = 30
RESET_HOURS = 24
MIN_PASSWORD, MAX_PASSWORD = 12, 200
ATTEMPT_WINDOW_MINUTES = 15
MAX_PER_EMAIL, MAX_PER_ADDRESS = 8, 30

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AccountError(TrailTrainingError):
    """Something the person can fix; shown as is."""


class TooManyAttempts(AccountError):
    pass


@dataclass(frozen=True)
class User:
    id: UUID
    email: str
    is_owner: bool
    timezone: str
    goal: str
    lifestyle_notes: str
    plan_days: int


_USER_COLUMNS = "u.id, u.email, u.is_owner, u.timezone, u.goal, u.lifestyle_notes, u.plan_days"


def _user(row: Row) -> User:
    return User(**{k: row[k] for k in User.__dataclass_fields__})


def clean_email(raw: str) -> str:
    email = raw.strip().lower()
    if len(email) > 254 or not _EMAIL.match(email):
        raise AccountError(message="That email address doesn't look right.")
    return email


def _check_password(password: str) -> None:
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise AccountError(message=f"Use a password of at least {MIN_PASSWORD} characters.")


def count_attempt(conn: Conn, keys: KeyRing, *, email: str, address: str) -> None:
    """Record an attempt; refuse when there were too many. Commit even if sign-in fails."""
    conn.execute(
        "DELETE FROM auth_attempts WHERE attempted_at < now() - make_interval(mins => %s)",
        (ATTEMPT_WINDOW_MINUTES,),
    )
    for text, limit in ((f"email:{email}", MAX_PER_EMAIL), (f"ip:{address}", MAX_PER_ADDRESS)):
        key = keys.fingerprint(text)
        conn.execute("INSERT INTO auth_attempts (key) VALUES (%s)", (key,))
        row = conn.execute(
            "SELECT count(*) AS n FROM auth_attempts WHERE key = %s", (key,)
        ).fetchone()
        if row and row["n"] > limit:
            raise TooManyAttempts(
                message="Too many attempts.", hint=f"Wait {ATTEMPT_WINDOW_MINUTES} minutes."
            )


def create_user(conn: Conn, email: str, password: str, *, timezone: str, is_owner: bool) -> User:
    _check_password(password)
    try:
        row = conn.execute(
            "INSERT INTO users AS u (email, password_hash, timezone, is_owner, consented_at, "
            f"consent_version) VALUES (%s, %s, %s, %s, now(), %s) RETURNING {_USER_COLUMNS}",
            (email, hash_password(password), timezone, is_owner, CONSENT_VERSION),
        ).fetchone()
    except UniqueViolation as err:
        raise AccountError(message="There is already an account with this email.") from err
    assert row is not None
    return _user(row)


def check_login(conn: Conn, email: str, password: str) -> User:
    row = conn.execute(
        f"SELECT {_USER_COLUMNS}, u.password_hash FROM users u WHERE email = %s", (email,)
    ).fetchone()
    if not password_matches(row["password_hash"] if row else None, password) or row is None:
        raise AccountError(message="The email or password is wrong.")
    return _user(row)


def confirm_password(conn: Conn, user_id: UUID, password: str) -> None:
    row = conn.execute("SELECT password_hash FROM users WHERE id = %s", (user_id,)).fetchone()
    if not password_matches(row["password_hash"] if row else None, password):
        raise AccountError(message="That password is wrong.")


def start_session(conn: Conn, user_id: UUID) -> str:
    token = new_token()
    conn.execute("DELETE FROM sessions WHERE expires_at < now()")
    conn.execute(
        "INSERT INTO sessions (token_hash, user_id, expires_at) "
        "VALUES (%s, %s, now() + make_interval(days => %s))",
        (token_hash(token), user_id, SESSION_DAYS),
    )
    return token


def session_user(conn: Conn, token: str) -> Optional[User]:
    row = conn.execute(
        f"SELECT {_USER_COLUMNS} FROM sessions s JOIN users u ON u.id = s.user_id "
        "WHERE s.token_hash = %s AND s.expires_at > now()",
        (token_hash(token),),
    ).fetchone()
    return _user(row) if row else None


def end_session(conn: Conn, token: str) -> None:
    conn.execute("DELETE FROM sessions WHERE token_hash = %s", (token_hash(token),))


def new_reset_token(conn: Conn, email: str) -> str:
    """For the operator to send: the app has no email service of its own."""
    row = conn.execute("SELECT id FROM users WHERE email = %s", (clean_email(email),)).fetchone()
    if row is None:
        raise AccountError(message="No account has this email.")
    token = new_token()
    conn.execute("DELETE FROM password_resets WHERE user_id = %s", (row["id"],))
    conn.execute(
        "INSERT INTO password_resets (token_hash, user_id, expires_at) "
        "VALUES (%s, %s, now() + make_interval(hours => %s))",
        (token_hash(token), row["id"], RESET_HOURS),
    )
    return token


def reset_password(conn: Conn, token: str, password: str) -> None:
    """Set a new password with a one-time link, and sign out everywhere."""
    _check_password(password)
    row = conn.execute(
        "DELETE FROM password_resets WHERE token_hash = %s AND expires_at > now() "
        "RETURNING user_id",
        (token_hash(token),),
    ).fetchone()
    if row is None:
        raise AccountError(message="This link has expired or was already used.")
    conn.execute(
        "UPDATE users SET password_hash = %s WHERE id = %s",
        (hash_password(password), row["user_id"]),
    )
    conn.execute("DELETE FROM sessions WHERE user_id = %s", (row["user_id"],))


def save_profile(
    conn: Conn, user_id: UUID, *, goal: str, lifestyle_notes: str, plan_days: int, timezone: str
) -> None:
    conn.execute(
        "UPDATE users SET goal = %s, lifestyle_notes = %s, plan_days = %s, timezone = %s "
        "WHERE id = %s",
        (goal, lifestyle_notes, plan_days, timezone, user_id),
    )


def _cancel_jobs(conn: Conn, user_id: UUID) -> None:
    # Running work checks this before it saves, so nothing reappears after a deletion.
    conn.execute(
        "UPDATE jobs SET status = 'cancelled', finished_at = now() "
        "WHERE user_id = %s AND status = 'running'",
        (user_id,),
    )


def delete_training_data(conn: Conn, user_id: UUID) -> None:
    """Everything except the account itself."""
    _cancel_jobs(conn, user_id)
    for table in ("activities", "wellness_days", "plans", "chats", "intervals_connections"):
        conn.execute(f"DELETE FROM {table} WHERE user_id = %s", (user_id,))
    conn.execute("DELETE FROM jobs WHERE user_id = %s AND status <> 'cancelled'", (user_id,))
    conn.execute("UPDATE users SET goal = '', lifestyle_notes = '' WHERE id = %s", (user_id,))


def delete_account(conn: Conn, user_id: UUID) -> None:
    _cancel_jobs(conn, user_id)
    conn.execute("DELETE FROM users WHERE id = %s", (user_id,))
