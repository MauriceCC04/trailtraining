# src/trailtraining/data/strava.py

from __future__ import annotations

import contextlib
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, cast
from urllib.parse import urlencode

import requests

from trailtraining.util.errors import AppRejectedError, ConfigError, ExternalServiceError

log = logging.getLogger(__name__)

DEFAULT_REDIRECT_URI = "http://127.0.0.1:5000/authorization"

# Strava OAuth endpoints
STRAVA_AUTHORIZE_URL = "https://www.strava.com/oauth/authorize"
STRAVA_TOKEN_URL = "https://www.strava.com/oauth/token"

# Reuse a single session (E: connection pooling)
_SESSION = requests.Session()


def _json_dict(resp: requests.Response) -> dict[str, Any]:
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object response")
    return cast(dict[str, Any], data)


def _json_dict_or_none(resp: requests.Response) -> dict[str, Any] | None:
    data = resp.json()
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object response")
    return cast(dict[str, Any], data)


def _get_env(name: str, required: bool = True, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name, default)
    if required and (value is None or value.strip() == ""):
        raise RuntimeError(
            f"Missing environment variable: {name}\n"
            f"Set it in your shell or a .env file (but do NOT commit secrets)."
        )
    return value


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        from trailtraining.home import settings_hint

        profile = os.getenv("TRAILTRAINING_PROFILE", "default")
        raise ConfigError(
            message=f"Missing setting: {name}",
            hint=(
                f"Run `trailtraining --profile {profile} connect` for step-by-step setup (or add "
                f"it to {settings_hint(profile)}; it's on your Strava API settings page)."
            ),
        )
    return value.strip()


@dataclass(frozen=True)
class StravaOAuthConfig:
    client_id: str
    client_secret: str
    redirect_uri: str
    scope: str = "read,activity:read_all"

    @staticmethod
    def from_env() -> StravaOAuthConfig:
        return StravaOAuthConfig(
            client_id=_require_env("STRAVA_CLIENT_ID"),
            client_secret=_require_env("STRAVA_CLIENT_SECRET"),
            redirect_uri=(os.getenv("STRAVA_REDIRECT_URI") or "").strip() or DEFAULT_REDIRECT_URI,
            scope=os.getenv("STRAVA_SCOPE", "read,activity:read_all"),
        )


def default_token_path() -> Path:
    base_dir = Path(
        os.getenv("TRAILTRAINING_BASE_DIR", str(Path.home() / ".trailtraining"))
    ).expanduser()
    token_dir = base_dir / "tokens"
    token_dir.mkdir(parents=True, exist_ok=True)
    return token_dir / "strava_token.json"


def build_authorize_url(
    config: StravaOAuthConfig, state: Optional[str] = None, *, always_ask: bool = False
) -> tuple[str, str]:
    if state is None:
        state = secrets.token_urlsafe(24)

    params = {
        "client_id": config.client_id,
        "redirect_uri": config.redirect_uri,
        "response_type": "code",
        "approval_prompt": "force" if always_ask else "auto",
        "scope": config.scope,
        "state": state,
    }
    return f"{STRAVA_AUTHORIZE_URL}?{urlencode(params)}", state


def exchange_code_for_token(
    config: StravaOAuthConfig, code: str, session: requests.Session = _SESSION
) -> dict[str, Any]:
    resp = session.post(
        STRAVA_TOKEN_URL,
        data={
            "client_id": config.client_id,
            "client_secret": config.client_secret,
            "code": code,
            "grant_type": "authorization_code",
        },
        timeout=30,
    )
    if not resp.ok:
        if '"application"' in resp.text.lower():
            raise AppRejectedError(
                message="Strava didn't accept this Client ID and Client Secret",
                hint="Copy both again from https://www.strava.com/settings/api "
                "(the secret is not the Access Token), then run `connect`.",
            )
        raise ExternalServiceError(
            message=f"Strava rejected the authorization code (HTTP {resp.status_code}).",
            hint=(
                "Check STRAVA_CLIENT_ID and STRAVA_CLIENT_SECRET in your profile, then rerun "
                f"`auth-strava --force`. Strava said: {resp.text[:200]}"
            ),
        )
    return _json_dict(resp)


def refresh_access_token(
    config: StravaOAuthConfig, refresh_token: str, session: requests.Session = _SESSION
) -> dict[str, Any]:
    resp = session.post(
        STRAVA_TOKEN_URL,
        data={
            "client_id": config.client_id,
            "client_secret": config.client_secret,
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return _json_dict(resp)


def load_token(path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    path = path or default_token_path()
    if not path.exists():
        return None

    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("Token file must contain a JSON object")
    return cast(dict[str, Any], raw)


def save_token(token: dict[str, Any], path: Optional[Path] = None) -> Path:
    path = path or default_token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # The token grants access to the athlete's Strava data: keep it private (0600).
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(token, separators=(",", ":"), ensure_ascii=False))
    with contextlib.suppress(OSError):
        os.chmod(path, 0o600)  # tighten files created by older versions
    return path


def token_is_valid(token: dict[str, Any], leeway_seconds: int = 60) -> bool:
    expires_at = token.get("expires_at")
    if not isinstance(expires_at, (int, float)):
        return False
    return time.time() < (float(expires_at) - leeway_seconds)


def get_valid_token(
    config: StravaOAuthConfig, token_path: Optional[Path] = None
) -> Optional[dict[str, Any]]:
    token_path = token_path or default_token_path()
    token = load_token(token_path)
    if token is None:
        return None

    if token_is_valid(token):
        return token

    refresh_token_value = token.get("refresh_token")
    if not refresh_token_value:
        return None

    try:
        new_token = refresh_access_token(config, refresh_token_value)
    except requests.HTTPError as err:
        status = err.response.status_code if err.response is not None else None
        if status in (400, 401, 403):
            # Refresh token revoked or app credentials changed: fall back to a fresh sign-in.
            log.warning(
                "Strava refresh token was rejected (HTTP %s); a new sign-in is needed.", status
            )
            return None
        raise
    # A refresh reply doesn't repeat whose account it is.
    if isinstance(token.get("athlete"), dict):
        new_token.setdefault("athlete", token["athlete"])
    save_token(new_token, token_path)
    return new_token
