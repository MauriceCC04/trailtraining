"""Connecting a person's Intervals.icu account.

Intervals.icu's API terms only let an app with several users connect people through its own
sign-in (OAuth); it may not collect their personal API keys. So a pasted key is accepted
for the owner of this installation only, for their own data. Either way the credential is
encrypted before it is stored.
"""

from __future__ import annotations

import base64
import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Literal, Optional
from urllib.parse import urlencode
from uuid import UUID

import requests

from trailtraining.hosted.accounts import AccountError
from trailtraining.hosted.db import Conn
from trailtraining.hosted.security import KeyRing, new_token, token_hash
from trailtraining.hosted.settings import HostedSettings

log = logging.getLogger(__name__)

SCOPES = "ACTIVITY:READ,WELLNESS:READ"
STATE_MINUTES = 15
TIMEOUT = 20

Kind = Literal["oauth", "api_key"]


@dataclass(frozen=True)
class Credential:
    kind: Kind
    secret: str
    athlete_id: str
    athlete_name: str


def _context(user_id: UUID) -> str:
    return f"intervals:{user_id}"


def _headers(kind: str, secret: str) -> dict[str, str]:
    if kind == "oauth":
        return {"Authorization": f"Bearer {secret}"}
    return {"Authorization": "Basic " + base64.b64encode(f"API_KEY:{secret}".encode()).decode()}


def start_oauth(conn: Conn, settings: HostedSettings, user_id: UUID) -> str:
    """The Intervals.icu page to send the person to."""
    if not settings.oauth_ready:
        raise AccountError(message="Connecting through Intervals.icu isn't set up yet.")
    state, verifier = new_token(), new_token()
    conn.execute("DELETE FROM oauth_states WHERE expires_at < now() OR user_id = %s", (user_id,))
    conn.execute(
        "INSERT INTO oauth_states (state_hash, user_id, verifier, expires_at) "
        "VALUES (%s, %s, %s, now() + make_interval(mins => %s))",
        (token_hash(state), user_id, verifier, STATE_MINUTES),
    )
    digest = hashlib.sha256(verifier.encode()).digest()
    query = {
        "client_id": settings.intervals_client_id,
        "redirect_uri": settings.oauth_redirect,
        "scope": SCOPES,
        "state": state,
        "code_challenge": base64.urlsafe_b64encode(digest).decode().rstrip("="),
        "code_challenge_method": "S256",
    }
    return f"{settings.intervals_url}/oauth/authorize?{urlencode(query)}"


def take_verifier(conn: Conn, user_id: UUID, state: str) -> str:
    """Each state works once, and only for the person who started."""
    row = conn.execute(
        "DELETE FROM oauth_states WHERE state_hash = %s AND user_id = %s AND expires_at > now() "
        "RETURNING verifier",
        (token_hash(state), user_id),
    ).fetchone()
    if row is None:
        raise AccountError(message="This connection attempt has expired.", hint="Start it again.")
    return str(row["verifier"])


def exchange_code(settings: HostedSettings, code: str, verifier: str) -> Credential:
    failed = AccountError(
        message="Intervals.icu didn't complete the connection.", hint="Try again."
    )
    try:
        resp = requests.post(
            f"{settings.intervals_url}/api/oauth/token",
            data={
                "client_id": settings.intervals_client_id,
                "client_secret": settings.intervals_client_secret,
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": settings.oauth_redirect,
            },
            timeout=TIMEOUT,
        )
        body: Any = resp.json() if resp.ok else {}
    except (requests.RequestException, ValueError) as err:
        raise failed from err
    if not isinstance(body, dict) or not body.get("access_token"):
        log.warning("Intervals.icu token request failed (HTTP %s)", resp.status_code)
        raise failed
    granted = str(body.get("scope") or SCOPES)
    if not all(
        any(part in granted for part in (s, s.replace("READ", "WRITE"))) for s in SCOPES.split(",")
    ):
        raise AccountError(
            message="The app needs to read both your activities and your wellness data.",
            hint="Connect again and leave both ticked.",
        )
    athlete = body.get("athlete") or {}
    return Credential(
        "oauth",
        str(body["access_token"]),
        str(athlete.get("id") or "0"),
        str(athlete.get("name") or ""),
    )


def check_key(settings: HostedSettings, api_key: str) -> Credential:
    try:
        resp = requests.get(
            f"{settings.intervals_url}/api/v1/athlete/0",
            headers=_headers("api_key", api_key),
            timeout=TIMEOUT,
        )
        body: Any = resp.json() if resp.ok else {}
    except (requests.RequestException, ValueError) as err:
        raise AccountError(message="Intervals.icu can't be reached.", hint="Try again.") from err
    if resp.status_code in (401, 403):
        raise AccountError(message="Intervals.icu didn't accept this key.", hint="Copy it again.")
    if not isinstance(body, dict) or not body.get("id"):
        raise AccountError(message="Intervals.icu didn't answer as expected.", hint="Try again.")
    return Credential("api_key", api_key, str(body["id"]), str(body.get("name") or ""))


def save(conn: Conn, keys: KeyRing, user_id: UUID, credential: Credential) -> None:
    """Store it encrypted. Connecting a different athlete removes the old one's data."""
    old = conn.execute(
        "SELECT athlete_id FROM intervals_connections WHERE user_id = %s FOR UPDATE", (user_id,)
    ).fetchone()
    if old and old["athlete_id"] != credential.athlete_id:
        for table in ("activities", "wellness_days", "plans", "chats"):
            conn.execute(f"DELETE FROM {table} WHERE user_id = %s", (user_id,))
    conn.execute(
        """
        INSERT INTO intervals_connections (user_id, kind, secret_encrypted, athlete_id, athlete_name)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            kind = excluded.kind, secret_encrypted = excluded.secret_encrypted,
            athlete_id = excluded.athlete_id, athlete_name = excluded.athlete_name,
            connected_at = now(), last_synced_at = NULL
        """,
        (
            user_id,
            credential.kind,
            keys.encrypt(credential.secret, context=_context(user_id)),
            credential.athlete_id,
            credential.athlete_name,
        ),
    )


def load(conn: Conn, keys: KeyRing, user_id: UUID) -> Optional[Credential]:
    row = conn.execute(
        "SELECT kind, secret_encrypted, athlete_id, athlete_name FROM intervals_connections "
        "WHERE user_id = %s",
        (user_id,),
    ).fetchone()
    if row is None:
        return None
    secret = keys.decrypt(bytes(row["secret_encrypted"]), context=_context(user_id))
    return Credential(row["kind"], secret, row["athlete_id"], row["athlete_name"])


def reencrypt_all(conn: Conn, keys: KeyRing) -> int:
    """After a new key was put first in ENCRYPTION_KEYS."""
    rows = conn.execute(
        "SELECT user_id, secret_encrypted FROM intervals_connections FOR UPDATE"
    ).fetchall()
    for row in rows:
        context = _context(row["user_id"])
        secret = keys.decrypt(bytes(row["secret_encrypted"]), context=context)
        conn.execute(
            "UPDATE intervals_connections SET secret_encrypted = %s WHERE user_id = %s",
            (keys.encrypt(secret, context=context), row["user_id"]),
        )
    return len(rows)


def revoke(settings: HostedSettings, credential: Optional[Credential]) -> None:
    """Tell Intervals.icu to end the app's access. Our copy is deleted whatever it answers."""
    if credential is None or credential.kind != "oauth":
        return
    try:
        resp = requests.delete(
            f"{settings.intervals_url}/api/v1/disconnect-app",
            headers=_headers("oauth", credential.secret),
            timeout=TIMEOUT,
        )
        if not resp.ok:
            log.warning("Intervals.icu disconnect returned HTTP %s", resp.status_code)
    except requests.RequestException as err:
        log.warning("Intervals.icu disconnect failed: %s", type(err).__name__)
