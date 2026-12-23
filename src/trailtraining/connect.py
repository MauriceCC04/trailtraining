"""`trailtraining connect`: link Strava step by step.

Finds or creates the Strava API app, signs in, and checks that data really arrives, so
a new person doesn't have to know about client IDs, ports or callback domains.
"""

from __future__ import annotations

import contextlib
import getpass
import os
import sys
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

import requests

from trailtraining.util.errors import (
    AppRejectedError,
    ConfigError,
    ExternalServiceError,
    TrailTrainingError,
)

InputFn = Callable[[str], str]

SETTINGS_URL = "https://www.strava.com/settings/api"
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class StravaApp:
    client_id: str
    client_secret: str
    owner: str = ""  # the profile it was found in; "" = this profile or shared


def _yes(input_fn: InputFn, question: str, *, default: bool = True) -> bool:
    answer = input_fn(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not answer else answer.startswith("y")


def _app_from(values: dict[str, str], owner: str = "") -> Optional[StravaApp]:
    cid = (values.get("STRAVA_CLIENT_ID") or "").strip()
    secret = (values.get("STRAVA_CLIENT_SECRET") or "").strip()
    return StravaApp(cid, secret, owner) if cid and secret else None


def other_apps(profile: str, *, exclude: tuple[str, ...] = ()) -> list[StravaApp]:
    """Strava apps already set up for other people on this computer."""
    from trailtraining import home
    from trailtraining.settings import read_profile_values

    found: dict[str, StravaApp] = {}
    for info in home.list_profiles():
        if info.name == profile:
            continue
        app = _app_from(read_profile_values(home.settings_file(info.name)), info.name)
        if app and app.client_id not in exclude:
            found.setdefault(app.client_id, app)
    return list(found.values())


def _athlete_id(token: Optional[dict[str, Any]]) -> Optional[str]:
    athlete = (token or {}).get("athlete")
    value = athlete.get("id") if isinstance(athlete, dict) else None
    return str(value) if value else None


def same_account_as(token: dict[str, Any], profile: str) -> Optional[str]:
    """Another profile already connected to this Strava account, if any."""
    from trailtraining import home
    from trailtraining.data.strava import load_token

    mine = _athlete_id(token)
    if mine is None:
        return None
    for info in home.list_profiles():
        if info.name == profile:
            continue
        try:
            other = load_token(home.default_data_dir(info.name) / "tokens" / "strava_token.json")
        except (OSError, ValueError):
            continue
        if _athlete_id(other) == mine:
            return info.name
    return None


def _save_app(profile: str, app: StravaApp) -> None:
    from trailtraining.settings import set_value

    set_value(profile, "STRAVA_CLIENT_ID", app.client_id)
    set_value(profile, "STRAVA_CLIENT_SECRET", app.client_secret)
    os.environ["STRAVA_CLIENT_ID"] = app.client_id
    os.environ["STRAVA_CLIENT_SECRET"] = app.client_secret


def _create_app(
    input_fn: InputFn, secret_fn: InputFn, *, open_browser: bool, callback_host: str
) -> StravaApp:
    print(
        "\nStrava needs you to create a small 'API app' once. It takes about two minutes.\n"
        "The Strava account that creates it needs a paid Strava subscription.\n"
    )
    print(f"1. Open {SETTINGS_URL} and sign in.")
    print("2. Fill in the form. Only the last field matters:")
    print("     Application name:              TrailTraining")
    print("     Website:                       http://localhost")
    print(f"     Authorization Callback Domain: {callback_host}")
    print("3. Copy the Client ID and Client Secret it shows you.\n")
    if open_browser:
        input_fn("Press Enter to open the page in your browser... ")
        _open(SETTINGS_URL)
    while True:
        client_id = input_fn("Client ID (a number): ").strip()
        if client_id.isdigit():
            break
        print("  That should be a number, for example 123456.")
    while True:
        secret = secret_fn("Client Secret (hidden while you paste): ").strip()
        if secret:
            return StravaApp(client_id, secret)
        print("  Nothing was pasted. Copy the Client Secret, not the Access Token.")


def _open(url: str) -> None:
    with contextlib.suppress(Exception):  # depends on the desktop
        webbrowser.open(url)


def _choose_app(
    profile: str,
    input_fn: InputFn,
    secret_fn: InputFn,
    *,
    open_browser: bool,
    callback_host: str,
    exclude: tuple[str, ...] = (),
) -> StravaApp:
    for app in other_apps(profile, exclude=exclude):
        print(f"\n'{app.owner}' already has a Strava app on this computer.")
        print(
            "You can share it: each person still signs in with their own Strava account.\n"
            f"Its owner must first upgrade it from single-player mode at {SETTINGS_URL}."
        )
        if _yes(input_fn, f"Use {app.owner}'s app?"):
            return app
    return _create_app(input_fn, secret_fn, open_browser=open_browser, callback_host=callback_host)


def _check_access(token: dict[str, Any]) -> None:
    """One small request: signing in can work while the app itself is switched off."""
    from trailtraining.pipelines import strava

    with requests.Session() as session:
        strava._api_get(
            session,
            strava.ACTIVITIES_PATH,
            str(token.get("access_token") or ""),
            params={"per_page": 1},
        )


def run_connect(
    profile: str,
    *,
    force: bool = False,
    open_browser: bool = True,
    input_fn: InputFn = input,
    secret_fn: InputFn = getpass.getpass,
    interactive: Optional[bool] = None,
) -> None:
    from trailtraining import config
    from trailtraining.data.strava import (
        StravaOAuthConfig,
        default_token_path,
        get_valid_token,
        save_token,
    )
    from trailtraining.pipelines import strava

    config.ensure_directories()
    cmd = "trailtraining" if profile == "default" else f"trailtraining --profile {profile}"
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        raise ConfigError(
            message="Connecting Strava asks a few questions, so it needs a terminal.",
            hint=f"Open a terminal and run `{cmd} connect`.",
        )

    print(f"Connecting Strava for '{profile}'.")
    callback_host = strava.callback_host()
    app = _app_from(dict(os.environ))
    configured = app
    tried: tuple[str, ...] = ()
    if app and not force:
        try:
            token = get_valid_token(StravaOAuthConfig.from_env())
            if token:
                _check_access(token)
                print(f"✅ Already connected{_named(token)}.")
                print(f"To connect a different account, run `{cmd} connect --force`.")
                return
        except TrailTrainingError as err:
            print(f"\n⚠️  The current connection doesn't work: {err.message}.")
            if isinstance(err, AppRejectedError):
                print(f"   {err.hint}")
                tried, app = (app.client_id,), None

    for _attempt in range(MAX_ATTEMPTS):
        if app is None:
            app = _choose_app(
                profile,
                input_fn,
                secret_fn,
                open_browser=open_browser,
                callback_host=callback_host,
                exclude=tried,
            )
        print(
            "\nYour browser will ask you to approve access. "
            f"Check that it shows the right person ('{profile}'); if not, sign out of Strava first."
        )
        cfg = StravaOAuthConfig(
            client_id=app.client_id,
            client_secret=app.client_secret,
            redirect_uri=strava.redirect_uri_for_sign_in(),
        )
        try:
            token = strava.sign_in(cfg, open_browser=open_browser)
            _check_access(token)
        except ExternalServiceError as err:
            print(f"\n⚠️  {err.message}")
            if err.hint:
                print(f"   {err.hint}")
            if isinstance(err, AppRejectedError):
                question = "Set up a different Strava app, or enter these details again?"
            else:
                question = "Try again?"
            if not _yes(input_fn, question):
                raise
            if isinstance(err, AppRejectedError):
                tried, app = (*tried, app.client_id), None
            continue

        if twin := same_account_as(token, profile):
            print(f"\n⚠️  This is the same Strava account that '{twin}' uses.")
            if not _yes(input_fn, f"Use it for '{profile}' too?", default=False):
                print(
                    "Sign out of Strava in your browser, sign in as the right person, then retry."
                )
                input_fn("Press Enter when you're ready... ")
                continue

        if app != configured:
            _save_app(profile, app)
        save_token(token, default_token_path())
        print(f"\n✅ Connected{_named(token)}.")
        print(f"Next: {cmd} today")
        return
    raise ExternalServiceError(
        message="Strava isn't connected yet.", hint=f"Run `{cmd} connect` to try again."
    )


def _named(token: dict[str, Any]) -> str:
    from trailtraining.pipelines.strava import athlete_name

    name = athlete_name(token)
    return f" to {name}'s Strava account" if name else ""
