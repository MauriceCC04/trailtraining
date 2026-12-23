"""`trailtraining connect`: the guided Strava setup."""

from __future__ import annotations

import json
import os
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from trailtraining import connect
from trailtraining.data import strava as strava_data
from trailtraining.pipelines import strava
from trailtraining.util.errors import AppRejectedError, ConfigError, ExternalServiceError


def _answers(*values: str) -> Callable[[str], str]:
    queue = list(values)

    def ask(_prompt: str) -> str:
        assert queue, f"unexpected question: {_prompt}"
        return queue.pop(0)

    return ask


def _token(athlete_id: int, name: str = "Ann") -> dict[str, Any]:
    return {
        "access_token": f"t{athlete_id}",
        "refresh_token": "r",
        "expires_at": 9999999999,
        "athlete": {"id": athlete_id, "firstname": name, "lastname": "Example"},
    }


@pytest.fixture
def people(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`me` is connected; `mom` is new."""
    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path))
    monkeypatch.setenv("TRAILTRAINING_PROFILE", "mom")
    monkeypatch.setenv("TRAILTRAINING_BASE_DIR", str(tmp_path / "mom" / ".data"))
    for key in ("STRAVA_CLIENT_ID", "STRAVA_CLIENT_SECRET", "STRAVA_REDIRECT_URI"):
        monkeypatch.setenv(key, "")
    for name in ("me", "mom"):
        (tmp_path / name / ".data" / "tokens").mkdir(parents=True)
        (tmp_path / name / "settings.env").write_text("")
    (tmp_path / "me" / "settings.env").write_text(
        "STRAVA_CLIENT_ID=111\nSTRAVA_CLIENT_SECRET=my-secret\n"
    )
    (tmp_path / "me" / ".data" / "tokens" / "strava_token.json").write_text(json.dumps(_token(1)))
    monkeypatch.setattr(connect, "_check_access", lambda _token: None)
    return tmp_path


def _settings(root: Path) -> str:
    return (root / "mom" / "settings.env").read_text()


def test_new_person_can_share_the_app_already_on_this_computer(
    people: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    used: list[str] = []

    def sign_in(cfg: Any, **_kw: Any) -> dict[str, Any]:
        used.append(cfg.client_id)
        return _token(2, "Mom")

    monkeypatch.setattr(strava, "sign_in", sign_in)
    connect.run_connect(
        "mom", input_fn=_answers("y"), secret_fn=_answers(), interactive=True, open_browser=False
    )
    assert used == ["111"]
    assert 'STRAVA_CLIENT_ID="111"' in _settings(people)
    saved = json.loads((people / "mom" / ".data" / "tokens" / "strava_token.json").read_text())
    assert saved["athlete"]["id"] == 2
    out = capsys.readouterr().out
    assert "Mom Example's Strava account" in out and "my-secret" not in out


def test_creating_an_app_checks_the_id_and_hides_the_secret(
    people: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(strava, "sign_in", lambda _cfg, **_kw: _token(2))
    connect.run_connect(
        "mom",
        input_fn=_answers("n", "abc", "222"),
        secret_fn=_answers("", "new-secret"),
        interactive=True,
        open_browser=False,
    )
    assert 'STRAVA_CLIENT_ID="222"' in _settings(people)
    out = capsys.readouterr().out
    assert "127.0.0.1" in out and "subscription" in out and "new-secret" not in out


def test_switched_off_app_offers_the_other_one(
    people: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The HTTP 403 case: her own app has no subscription, his does."""
    monkeypatch.setenv("STRAVA_CLIENT_ID", "999")
    monkeypatch.setenv("STRAVA_CLIENT_SECRET", "hers")
    strava_data.save_token(_token(2))
    used: list[str] = []

    def check(token: dict[str, Any]) -> None:
        if not used:
            raise AppRejectedError("switched off", "why")

    def sign_in(cfg: Any, **_kw: Any) -> dict[str, Any]:
        used.append(cfg.client_id)
        return _token(2)

    monkeypatch.setattr(connect, "_check_access", check)
    monkeypatch.setattr(strava, "sign_in", sign_in)
    connect.run_connect(
        "mom", input_fn=_answers("y"), secret_fn=_answers(), interactive=True, open_browser=False
    )
    assert used == ["111"] and '"111"' in _settings(people)


def test_warns_when_the_browser_connected_the_wrong_person(
    people: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    replies = [_token(1), _token(2, "Mom")]  # first the browser is still signed in as `me`
    monkeypatch.setattr(strava, "sign_in", lambda _cfg, **_kw: replies.pop(0))
    connect.run_connect(
        "mom",
        input_fn=_answers("y", "n", ""),
        secret_fn=_answers(),
        interactive=True,
        open_browser=False,
    )
    saved = json.loads((people / "mom" / ".data" / "tokens" / "strava_token.json").read_text())
    assert saved["athlete"]["id"] == 2
    assert "same Strava account that 'me' uses" in capsys.readouterr().out


def test_nothing_is_saved_when_sign_in_fails(people: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_cfg: Any, **_kw: Any) -> dict[str, Any]:
        raise ExternalServiceError("Timed out")

    monkeypatch.setattr(strava, "sign_in", fail)
    with pytest.raises(ExternalServiceError, match="Timed out"):
        connect.run_connect(
            "mom",
            input_fn=_answers("y", "n"),
            secret_fn=_answers(),
            interactive=True,
            open_browser=False,
        )
    assert _settings(people) == ""
    assert not (people / "mom" / ".data" / "tokens" / "strava_token.json").exists()


def test_already_connected_asks_nothing(
    people: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("STRAVA_CLIENT_ID", "111")
    monkeypatch.setenv("STRAVA_CLIENT_SECRET", "s")
    strava_data.save_token(_token(2))
    connect.run_connect("mom", input_fn=_answers(), secret_fn=_answers(), interactive=True)
    assert "Already connected" in capsys.readouterr().out


def test_needs_a_terminal(people: Path) -> None:
    with pytest.raises(ConfigError, match="terminal"):
        connect.run_connect("mom", interactive=False)


def test_busy_port_is_skipped_unless_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STRAVA_REDIRECT_URI", raising=False)
    with socket.socket() as blocker, socket.socket() as probe:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen()
        probe.bind(("127.0.0.1", 0))
        busy, free = blocker.getsockname()[1], probe.getsockname()[1]
        probe.close()
        monkeypatch.setattr(strava, "SIGN_IN_PORTS", (busy, free))
        assert strava.redirect_uri_for_sign_in() == f"http://127.0.0.1:{free}/authorization"
        monkeypatch.setenv("STRAVA_REDIRECT_URI", f"http://127.0.0.1:{busy}/x")
        assert strava.redirect_uri_for_sign_in().endswith(f":{busy}/x")


def test_sign_in_without_activity_access_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    class Server:
        scope = "read"

        def __init__(self, *_a: Any, **_kw: Any) -> None: ...
        def start(self) -> None: ...
        def close(self) -> None: ...
        def wait_for_code(self, timeout: float) -> str:
            return "code"

    monkeypatch.setattr(strava, "AuthCallbackServer", Server)
    cfg = strava_data.StravaOAuthConfig("1", "s", "http://127.0.0.1:5000/authorization")
    with pytest.raises(ExternalServiceError, match="without your activities"):
        strava.sign_in(cfg, open_browser=False)


def test_wrong_secret_is_explained_and_refresh_remembers_the_person(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Reply:
        ok = False
        status_code = 401
        text = '{"message":"Authorization Error","errors":[{"resource":"Application"}]}'

    class Session:
        def post(self, *_a: Any, **_kw: Any) -> Reply:
            return Reply()

    cfg = strava_data.StravaOAuthConfig("1", "s", "http://127.0.0.1:5000/authorization")
    session: Any = Session()
    with pytest.raises(AppRejectedError, match="Client ID and Client Secret"):
        strava_data.exchange_code_for_token(cfg, "code", session=session)

    path = tmp_path / "t.json"
    strava_data.save_token({**_token(7), "expires_at": 1}, path)
    monkeypatch.setattr(
        strava_data,
        "refresh_access_token",
        lambda *_a: {"access_token": "new", "expires_at": 9999999999},
    )
    refreshed = strava_data.get_valid_token(cfg, path)
    assert refreshed and refreshed["athlete"]["id"] == 7
    assert os.name == "nt" or path.stat().st_mode & 0o077 == 0
