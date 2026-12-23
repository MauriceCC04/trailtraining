"""
Pipeline: fetch Strava activities and write processing/strava_activities.json

Implements incremental fetch via `after` + meta file, connection pooling,
retries/backoff, and removes legacy pandas/stravalib/pickle dependencies.
"""

from __future__ import annotations

import os
import socket
import time
import webbrowser
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import requests

from trailtraining import config
from trailtraining.data.strava import (
    DEFAULT_REDIRECT_URI,
    StravaOAuthConfig,
    build_authorize_url,
    default_token_path,
    exchange_code_for_token,
    get_valid_token,
    save_token,
)
from trailtraining.util.errors import (
    AppRejectedError,
    ConfigError,
    DataValidationError,
    ExternalServiceError,
)
from trailtraining.util.http_retry import request_with_retry
from trailtraining.util.state import load_json, save_json
from trailtraining.web.auth_server import AuthCallbackServer

STRAVA_API_BASE = "https://www.strava.com/api/v3"
ACTIVITIES_PATH = "/athlete/activities"
SIGN_IN_PORTS = (5000, 8765, 8766, 8767)

DEFAULT_LOOKBACK_DAYS = int(os.getenv("TRAILTRAINING_STRAVA_LOOKBACK_DAYS", "365"))
MAX_PAGES = int(os.getenv("TRAILTRAINING_STRAVA_MAX_PAGES", "0"))
HARD_MAX_PAGES = int(os.getenv("TRAILTRAINING_STRAVA_HARD_MAX_PAGES", "1000"))
PER_PAGE = int(os.getenv("TRAILTRAINING_STRAVA_PER_PAGE", "200"))
AFTER_BUFFER_SECONDS = int(
    os.getenv("TRAILTRAINING_STRAVA_AFTER_BUFFER_SECONDS", str(7 * 24 * 3600))
)


def _parse_strava_datetime(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _request_with_retry(
    session: requests.Session, method: str, url: str, **kwargs: Any
) -> requests.Response:
    profile = os.getenv("TRAILTRAINING_PROFILE", "default")
    prefix = "trailtraining" if profile == "default" else f"trailtraining --profile {profile}"
    try:
        return request_with_retry(
            session,
            method,
            url,
            service_name="Strava",
            auth_hint="Your Strava sign-in has expired or was revoked. "
            f"Run `{prefix} auth-strava --force`.",
            **kwargs,
        )
    except ExternalServiceError as err:
        raise _explain_refusal(err) from err


def _explain_refusal(err: ExternalServiceError) -> ExternalServiceError:
    """Signing in again doesn't help when Strava has switched off the API app itself."""
    said = (err.hint or "").lower()
    if "HTTP 403" in err.message and "application" in said and "inactive" in said:
        return AppRejectedError(
            message="Strava has switched off the API app this profile uses",
            hint="Since 30 June 2026 the owner of a Strava API app needs a paid Strava "
            "subscription. Subscribe with that account, or run `connect` to use the app of "
            "someone else on this computer who has one (up to 10 people can share an app).",
        )
    return err


def _api_get(
    session: requests.Session, path: str, access_token: str, params: Optional[dict[str, Any]] = None
) -> Any:
    resp = _request_with_retry(
        session,
        "GET",
        f"{STRAVA_API_BASE}{path}",
        headers={"Authorization": f"Bearer {access_token}"},
        params=params or {},
    )
    try:
        return resp.json()
    except ValueError as err:
        raise ExternalServiceError(
            message="Strava JSON parse failed.",
            hint=f"HTTP {resp.status_code}: {resp.text[:300]}",
        ) from err


def _slim_activity(a: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": a.get("id"),
        "name": a.get("name"),
        "start_date": a.get("start_date"),
        "start_date_local": a.get("start_date_local"),
        "sport_type": a.get("sport_type"),
        "type": a.get("type"),
        "distance": a.get("distance"),
        "moving_time": a.get("moving_time"),
        "elapsed_time": a.get("elapsed_time"),
        "total_elevation_gain": a.get("total_elevation_gain"),
        "average_heartrate": a.get("average_heartrate"),
        "max_heartrate": a.get("max_heartrate"),
        "elev_low": a.get("elev_low"),
        "elev_high": a.get("elev_high"),
        "workout_type": a.get("workout_type"),
    }


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
AUTH_TIMEOUT_SECONDS = float(os.getenv("TRAILTRAINING_STRAVA_AUTH_TIMEOUT", "300"))


def _redirect_listen_address(redirect_uri: str) -> tuple[str, int, str]:
    """Return (host, port, path) the local callback server must listen on."""
    parsed = urlparse(redirect_uri)
    host = parsed.hostname or ""
    if parsed.scheme != "http" or host not in _LOOPBACK_HOSTS:
        raise ConfigError(
            message=f"STRAVA_REDIRECT_URI must point at this computer: got {redirect_uri!r}.",
            hint="Use something like http://127.0.0.1:5000/authorization, and set the "
            "Authorization Callback Domain in your Strava app to 127.0.0.1.",
        )
    try:
        port = parsed.port or 80
    except ValueError as err:
        raise ConfigError(
            message=f"STRAVA_REDIRECT_URI has an invalid port: {redirect_uri!r}.",
        ) from err
    return host, port, parsed.path or "/"


def callback_host() -> str:
    raw = (os.getenv("STRAVA_REDIRECT_URI") or "").strip() or DEFAULT_REDIRECT_URI
    return _redirect_listen_address(raw)[0]


def _port_free(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def redirect_uri_for_sign_in() -> str:
    """The configured address, or the first free port when none is configured.

    macOS uses port 5000 for AirPlay. Strava only checks the domain, so any port works.
    """
    configured = (os.getenv("STRAVA_REDIRECT_URI") or "").strip()
    if configured:
        return configured
    host, _port, path = _redirect_listen_address(DEFAULT_REDIRECT_URI)
    for port in SIGN_IN_PORTS:
        if _port_free(host, port):
            return f"http://{host}:{port}{path}"
    return DEFAULT_REDIRECT_URI


def athlete_name(token: dict[str, Any]) -> str:
    athlete = token.get("athlete")
    if not isinstance(athlete, dict):
        return ""
    return " ".join(str(athlete.get(k) or "") for k in ("firstname", "lastname")).strip()


def sign_in(cfg: StravaOAuthConfig, *, open_browser: bool = True) -> dict[str, Any]:
    """Ask for approval in the browser and return the new token (without saving it)."""
    host, port, path = _redirect_listen_address(cfg.redirect_uri)
    # Always show Strava's page: it names the account, so the wrong person isn't connected.
    url, state = build_authorize_url(cfg, always_ask=True)

    server = AuthCallbackServer(host, port, path, expected_state=state, service_name="Strava")
    server.start()
    try:
        print("\nOpen this URL to authorize Strava:\n")
        print(url)
        if open_browser:
            try:
                if webbrowser.open(url):
                    print("\n(Opened it in your browser.)")
            except Exception:  # pragma: no cover - depends on the desktop
                pass
        print(
            f"\nWaiting for you to approve it "
            f"(Ctrl+C to cancel, times out after {int(AUTH_TIMEOUT_SECONDS // 60)} min)."
        )
        print(
            "If Strava says the limit of connected athletes is exceeded, the app's owner has to "
            "upgrade it\nfrom single-player mode at https://www.strava.com/settings/api.\n"
        )
        code = server.wait_for_code(timeout=AUTH_TIMEOUT_SECONDS)
        granted = getattr(server, "scope", None)
    finally:
        server.close()

    if granted is not None and "activity:read" not in granted:
        raise ExternalServiceError(
            message="Strava access was approved without your activities",
            hint="Sign in again and leave the 'View data about your activities' boxes ticked.",
        )
    return exchange_code_for_token(cfg, code)


def _interactive_authorize(
    cfg: StravaOAuthConfig,
    token_path: Optional[Path] = None,
    *,
    open_browser: bool = True,
) -> dict[str, Any]:
    token = sign_in(cfg, open_browser=open_browser)
    save_token(token, token_path)
    if name := athlete_name(token):
        print(f"Connected to {name}'s Strava account.")
    return token


# Set while `today` runs: it may be a scheduled run with nobody there to sign in.
NO_SIGN_IN_ENV = "TRAILTRAINING_NO_INTERACTIVE_SIGN_IN"


def _get_or_auth_token(cfg: StravaOAuthConfig) -> dict[str, Any]:
    token = get_valid_token(cfg)
    if token:
        return token
    if os.getenv(NO_SIGN_IN_ENV):
        profile = os.getenv("TRAILTRAINING_PROFILE", "default")
        prefix = "trailtraining" if profile == "default" else f"trailtraining --profile {profile}"
        raise ConfigError(
            message=f"Strava needs you to sign in again: run `{prefix} auth-strava --force`"
        )
    return _interactive_authorize(cfg)


def auth_main(*, force: bool = False, open_browser: bool = True) -> None:
    config.ensure_directories()
    cfg = replace(StravaOAuthConfig.from_env(), redirect_uri=redirect_uri_for_sign_in())
    token_path = default_token_path()

    if not force:
        token = get_valid_token(cfg, token_path=token_path)
        if token:
            print(f"✅ Strava already authorized -> {token_path}")
            return

    _interactive_authorize(cfg, token_path, open_browser=open_browser)
    print(f"✅ Saved Strava token -> {token_path}")


def _compute_after_unix(
    existing: list[dict[str, Any]],
    meta: dict[str, Any],
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> int:
    max_ts = meta.get("max_start_date_ts")
    if isinstance(max_ts, (int, float)) and max_ts > 0:
        return max(0, int(max_ts) - AFTER_BUFFER_SECONDS)

    best: int = 0
    for a in existing:
        dt = _parse_strava_datetime(a.get("start_date"))
        if dt:
            ts = int(dt.timestamp())
            if ts > best:
                best = ts

    if best > 0:
        return max(0, best - AFTER_BUFFER_SECONDS)

    now = int(datetime.now(tz=timezone.utc).timestamp())
    return max(0, now - lookback_days * 86400)


def fetch_activities_incremental(
    session: requests.Session,
    access_token: str,
    *,
    after_unix: int,
    per_page: int = PER_PAGE,
    max_pages: int = MAX_PAGES,
    hard_max_pages: int = HARD_MAX_PAGES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out: list[dict[str, Any]] = []

    page = 1
    pages_fetched = 0
    hit_max_pages = False

    while True:
        if hard_max_pages > 0 and pages_fetched >= hard_max_pages:
            raise RuntimeError(
                f"Strava pagination exceeded TRAILTRAINING_STRAVA_HARD_MAX_PAGES={hard_max_pages}. "
                "Increase it if this is expected."
            )

        if max_pages > 0 and pages_fetched >= max_pages:
            hit_max_pages = True
            break

        items = _api_get(
            session,
            ACTIVITIES_PATH,
            access_token,
            params={"page": page, "per_page": per_page, "after": after_unix},
        )
        if not isinstance(items, list):
            raise DataValidationError(
                message="Unexpected Strava activities response.",
                hint=f"Expected a list for page {page}, got {type(items).__name__}.",
            )
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise DataValidationError(
                    message="Unexpected Strava activity item.",
                    hint=f"Page {page} item {idx} is {type(item).__name__}, expected dict.",
                )

        if not items:
            break

        out.extend(items)
        pages_fetched += 1

        if len(items) < per_page:
            break

        page += 1

    info = {
        "pages_fetched": pages_fetched,
        "per_page": per_page,
        "max_pages": max_pages,
        "hard_max_pages": hard_max_pages,
        "hit_max_pages": hit_max_pages,
    }
    return out, info


def _merge_by_id(
    existing: list[dict[str, Any]], new_items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for a in existing:
        if a.get("id") is not None:
            merged[str(a["id"])] = a
    for a in new_items:
        if a.get("id") is not None:
            merged[str(a["id"])] = a

    def key_fn(x: dict[str, Any]) -> tuple[int, int]:
        dt = _parse_strava_datetime(x.get("start_date"))
        ts = int(dt.timestamp()) if dt else 0
        return (ts, int(x.get("id") or 0))

    return sorted(merged.values(), key=key_fn, reverse=True)


def _drop_deleted(
    existing: list[dict[str, Any]], fetched: list[dict[str, Any]], *, after_unix: int
) -> list[dict[str, Any]]:
    """Forget saved activities from the re-fetched period that Strava no longer returns.

    Without this, a deleted duplicate keeps counting forever. An empty reply changes
    nothing, in case Strava had a hiccup.
    """
    if not fetched:
        return existing
    ids = {str(a.get("id")) for a in fetched}

    def gone(a: dict[str, Any]) -> bool:
        started = _parse_strava_datetime(a.get("start_date"))
        return (
            started is not None
            and started.timestamp() > after_unix + 1
            and str(a.get("id")) not in ids
        )

    return [a for a in existing if not gone(a)]


def main() -> None:
    print("Fetching Strava data...")
    runtime = config.current()
    config.ensure_directories(runtime)
    processing_dir = runtime.paths.processing_directory

    activities_path = str(processing_dir / "strava_activities.json")
    meta_path = str(processing_dir / "strava_meta.json")

    cfg = StravaOAuthConfig.from_env()
    token = _get_or_auth_token(cfg)

    access_token = token.get("access_token")
    if not access_token:
        raise RuntimeError("Strava token did not include access_token.")

    existing: list[dict[str, Any]] = load_json(activities_path, default=[]) or []
    meta: dict[str, Any] = load_json(meta_path, default={}) or {}

    after_unix = _compute_after_unix(existing, meta)

    session = requests.Session()
    raw_new, page_info = fetch_activities_incremental(session, access_token, after_unix=after_unix)

    if page_info.get("hit_max_pages"):
        print(
            "⚠️  Strava fetch hit TRAILTRAINING_STRAVA_MAX_PAGES limit. "
            "Set TRAILTRAINING_STRAVA_MAX_PAGES=0 (unlimited) or increase it to avoid truncation."
        )

    if not page_info.get("hit_max_pages"):
        kept = _drop_deleted(existing, raw_new, after_unix=after_unix)
        if len(kept) < len(existing):
            print(f"Removed {len(existing) - len(kept)} activities deleted on Strava.")
        existing = kept

    slim_new = [_slim_activity(a) for a in raw_new]
    merged = _merge_by_id(existing, slim_new)

    from trailtraining.pipelines import strava_streams

    strava_streams.carry_over_histograms(existing, merged)
    if strava_streams.streams_enabled():
        counts = strava_streams.fill_histograms(
            lambda i: strava_streams.fetch_hr_histogram(session, access_token, i), merged
        )
        if counts["fetched"] or counts["remaining"]:
            print(
                f"Heart-rate details: {counts['fetched']} activities updated"
                + (
                    f", {counts['remaining']} still to fetch on later runs"
                    if counts["remaining"]
                    else ""
                )
            )

    max_start_ts = 0
    for a in merged:
        dt = _parse_strava_datetime(a.get("start_date"))
        if dt:
            max_start_ts = max(max_start_ts, int(dt.timestamp()))

    meta_out = {
        "last_fetched_at": int(time.time()),
        "after_used": after_unix,
        "max_start_date_ts": max_start_ts,
        "count": len(merged),
        "new_count": len(slim_new),
        "pagination": page_info,
    }

    save_json(activities_path, merged, compact=True)
    save_json(meta_path, meta_out, compact=True)

    print(f"Saved {len(merged)} activities -> {activities_path}")
    if slim_new:
        print(f"(Fetched {len(slim_new)} new/updated since after={after_unix})")


if __name__ == "__main__":
    main()
