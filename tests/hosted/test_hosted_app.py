"""The hosted app end to end: real Postgres, real worker processes, fake outside services."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient
from psycopg.errors import CheckViolation
from trailtraining.hosted import accounts, connection, jobs, spending
from trailtraining.hosted.app import Services
from trailtraining.hosted.security import KeyRing, new_encryption_key

from tests.hosted.conftest import ORIGIN, PASSWORD
from tests.hosted.fake_services import API_KEY, STRAVA_NAME, Fakes

Sql = Callable[..., list[dict[str, Any]]]
ANNA, OWNER = "anna@example.com", "owner@example.com"


def sign_up(client: TestClient, email: str = ANNA, **extra: Any) -> Any:
    client.cookies.clear()
    body = {"email": email, "password": PASSWORD, "code": "let-me-in", "consent": True, **extra}
    return client.post("/api/signup", json=body)


def connect(client: TestClient) -> None:
    """Follow the sign-in to the fake Intervals.icu and back."""
    page = client.post("/api/connect/oauth").json()["url"]
    import requests

    back = requests.get(page, allow_redirects=False, timeout=10).headers["Location"]
    assert back.startswith(ORIGIN)
    reply = client.get(back.removeprefix(ORIGIN), follow_redirects=False)
    assert reply.headers["location"] == "/#connected"


def wait(client: TestClient, seconds: float = 60) -> dict[str, Any]:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        job = client.get("/api/job").json()
        if job["status"] != "running":
            assert isinstance(job, dict)
            return job
        time.sleep(0.1)
    raise AssertionError("the job didn't end")


def synced(client: TestClient, email: str = ANNA) -> None:
    assert sign_up(client, email).status_code == 200
    connect(client)
    assert client.post("/api/sync").status_code == 200
    job = wait(client)
    assert job["status"] == "done", job


def ask(client: TestClient, question: str, chat_id: Any = None) -> list[dict[str, Any]]:
    reply = client.post("/api/ask", json={"question": question, "chat_id": chat_id})
    assert reply.status_code == 200, reply.text
    return [json.loads(line) for line in reply.text.splitlines() if line]


# --- accounts -------------------------------------------------------------------------


def test_sign_up_sign_out_sign_in(client: TestClient, sql: Sql) -> None:
    assert client.get("/api/me").status_code == 401
    reply = sign_up(client, "Anna@Example.com ")
    assert reply.status_code == 200
    cookie = reply.headers["set-cookie"]
    assert "HttpOnly" in cookie and "samesite=lax" in cookie.lower()
    assert client.get("/api/me").json()["email"] == ANNA

    old = client.cookies.get("session")
    client.post("/api/logout")
    client.cookies.set("session", str(old))
    assert client.get("/api/me").status_code == 401  # ended on the server too

    client.cookies.clear()
    assert client.post("/api/login", json={"email": ANNA, "password": "x" * 12}).status_code == 400
    assert client.post("/api/login", json={"email": ANNA, "password": PASSWORD}).status_code == 200
    row = sql("SELECT password_hash, consented_at FROM users")[0]
    assert row["password_hash"].startswith("$argon2id$") and row["consented_at"]
    stored = [bytes(r["token_hash"]) for r in sql("SELECT token_hash FROM sessions")]
    assert str(client.cookies.get("session")).encode() not in stored


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"code": "wrong"}, 400),
        ({"password": "short"}, 400),
        ({"email": "nonsense"}, 400),
        ({"consent": False}, 422),
    ],
)
def test_sign_up_refuses(client: TestClient, change: dict[str, Any], status: int) -> None:
    reply = sign_up(client, **{"email": ANNA, **change})
    assert reply.status_code == status
    assert PASSWORD not in reply.text


def test_attempts_are_limited(client: TestClient) -> None:
    sign_up(client)
    codes = [
        client.post("/api/login", json={"email": ANNA, "password": "wrong password"}).status_code
        for _ in range(accounts.MAX_PER_EMAIL)
    ]
    assert codes[0] == 400 and codes[-1] == 429
    good = client.post("/api/login", json={"email": ANNA, "password": PASSWORD})
    assert good.status_code == 429


def test_other_sites_cannot_act_for_a_person(client: TestClient) -> None:
    sign_up(client)
    for origin in ("https://evil.example", "null", ""):
        assert client.post("/api/logout", headers={"Origin": origin}).status_code == 403
    assert client.get("/api/me").status_code == 200


def test_reset_link_works_once_and_signs_out(client: TestClient, services: Services) -> None:
    sign_up(client)
    with services.pool.connection() as conn:
        token = accounts.new_reset_token(conn, ANNA)
    new = {"token": token, "password": "another long password"}
    assert client.post("/api/reset", json=new).status_code == 200
    assert client.post("/api/reset", json=new).status_code == 400
    assert client.get("/api/me").status_code == 401
    login = {"email": ANNA, "password": new["password"]}
    assert client.post("/api/login", json=login).status_code == 200


# --- the credential -------------------------------------------------------------------


def test_credential_is_encrypted_and_bound_to_its_owner(
    client: TestClient, services: Services, sql: Sql
) -> None:
    sign_up(client)
    connect(client)
    row = sql("SELECT user_id, kind, secret_encrypted FROM intervals_connections")[0]
    blob = bytes(row["secret_encrypted"])
    assert row["kind"] == "oauth" and b"oauth-token" not in blob
    with services.pool.connection() as conn:
        found = connection.load(conn, services.keys, row["user_id"])
    assert found and found.secret == "oauth-token-i2"

    sign_up(client, "bea@example.com")
    bea = sql("SELECT id FROM users WHERE email = 'bea@example.com'")[0]["id"]
    sql("UPDATE intervals_connections SET user_id = %s", bea)
    with services.pool.connection() as conn, pytest.raises(Exception, match="decrypted"):
        connection.load(conn, services.keys, bea)


def test_changing_the_encryption_key(client: TestClient, services: Services, sql: Sql) -> None:
    sign_up(client)
    connect(client)
    user = sql("SELECT id FROM users")[0]["id"]
    new = new_encryption_key("new")
    old_key = services.settings.encryption_keys
    with services.pool.connection() as conn:
        assert connection.reencrypt_all(conn, KeyRing(f"{new},{old_key}")) == 1
        found = connection.load(conn, KeyRing(new), user)
    assert found and found.secret == "oauth-token-i2"


def test_only_the_owner_can_paste_a_key(client: TestClient, sql: Sql) -> None:
    sign_up(client)
    assert client.get("/api/me").json()["can_use_key"] is False
    assert client.post("/api/connect/key", json={"api_key": API_KEY}).status_code == 403
    sign_up(client, OWNER)
    assert client.post("/api/connect/key", json={"api_key": "not-the-key"}).status_code == 400
    assert client.post("/api/connect/key", json={"api_key": API_KEY}).status_code == 200
    row = sql("SELECT kind, athlete_id, secret_encrypted FROM intervals_connections")[0]
    assert (row["kind"], row["athlete_id"]) == ("api_key", "i1")
    assert API_KEY.encode() not in bytes(row["secret_encrypted"])


def test_someone_elses_connection_attempt_is_refused(client: TestClient, sql: Sql) -> None:
    sign_up(client)
    state = client.post("/api/connect/oauth").json()["url"].split("state=")[1].split("&")[0]
    sign_up(client, "bea@example.com")
    reply = client.get(
        f"/connect/intervals/callback?code=good-code&state={state}", follow_redirects=False
    )
    assert reply.headers["location"] == "/#connect-failed"
    assert sql("SELECT 1 FROM intervals_connections") == []


# --- data, plan, chat -----------------------------------------------------------------


def test_sync_plan_and_chat(client: TestClient, fakes: Fakes, sql: Sql) -> None:
    synced(client)
    me = client.get("/api/me").json()
    assert me["activities"] > 30 and me["sources"] == ["Garmin"]
    assert me["connection"]["from_strava"] == 1
    assert 10 <= len(me["weeks"]) <= 12 and all(w["hours"] > 0 for w in me["weeks"][1:])
    assert sql("SELECT count(*) AS n FROM activities WHERE hr_histogram IS NOT NULL")[0]["n"] > 30

    goal = "50 km trail race on 12 June 2027"
    profile = {"goal": goal, "lifestyle_notes": "no trails on weekdays", "plan_days": 28}
    assert client.put("/api/profile", json=profile).status_code == 200
    assert client.post("/api/plan").status_code == 200
    job = wait(client)
    assert job["status"] == "done", job
    plan = client.get("/api/me").json()["plan"]
    assert len(plan["days"]) == 28 and plan["days"][0]["date"] > me["today"]
    assert "50" in plan["goal"] and plan["readiness"].startswith("Your readiness: ")
    assert not re.search(r"\.json|Guardrails|_hours", str(plan["notes"]))

    events = ask(client, "How were my last four weeks?")
    assert [e["type"] for e in events if e["type"] == "lookup"]
    done = events[-1]
    assert done["type"] == "done" and "4 times a week" in done["text"]
    again = ask(client, "And before that?", done["chat_id"])
    assert again[-1]["chat_id"] == done["chat_id"]
    messages = client.get(f"/api/chats/{done['chat_id']}").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"] * 2

    # A real plan request must fit in what one plan may cost, with room for a repair.
    settings = client.app.state.services.settings  # type: ignore[attr-defined]
    request = next(r for r in fakes.ai_requests if not r.get("stream"))
    worst = len(json.dumps(request)) * settings.ai.input_usd_per_mtok / 1_000_000
    worst += request["max_output_tokens"] * settings.ai.output_usd_per_mtok / 1_000_000
    print(f"plan request: {len(json.dumps(request))} bytes, at most ${worst:.3f}")
    assert request["max_output_tokens"] == 24_000 and worst < settings.plan_max_usd / 2

    # What the AI got: private routing, no Strava, no email, no credential.
    sent = json.dumps(fakes.ai_requests)
    assert all(
        r["provider"] == {"data_collection": "deny", "zdr": True} and r["max_output_tokens"]
        for r in fakes.ai_requests
    )
    assert goal in sent
    for secret in (STRAVA_NAME, ANNA, "oauth-token", "sk-test-secret"):
        assert secret not in sent
    assert "trailtraining coach" not in sent  # the page has no command line


def test_strava_rows_cannot_be_stored(client: TestClient, sql: Sql) -> None:
    synced(client)
    assert sql("SELECT 1 FROM activities WHERE name LIKE %s", f"%{STRAVA_NAME}%") == []
    with pytest.raises(CheckViolation):
        sql("UPDATE activities SET source = 'Strava'")


def test_people_only_see_their_own_data(client: TestClient, fakes: Fakes, sql: Sql) -> None:
    synced(client)
    chat_id = ask(client, "How am I doing?")[-1]["chat_id"]
    fakes.next_athlete = "i3"
    synced(client, "bea@example.com")
    assert client.get("/api/me").json()["chats"] == []
    assert client.get(f"/api/chats/{chat_id}").status_code == 404
    assert client.delete(f"/api/chats/{chat_id}").status_code == 200
    assert client.post("/api/ask", json={"question": "Hi", "chat_id": chat_id}).status_code == 400
    assert sql("SELECT count(*) AS n FROM chats")[0]["n"] == 1

    # Both at once, each in its own process: neither request may mention the other athlete.
    cookies = {}
    for email in (ANNA, "bea@example.com"):
        client.cookies.clear()
        client.post("/api/login", json={"email": email, "password": PASSWORD})
        cookies[email] = client.cookies.get("session")
    client.cookies.clear()
    fakes.ai_requests.clear()

    def plan(email: str) -> int:
        headers = {"Cookie": f"session={cookies[email]}"}
        return client.post("/api/plan", headers=headers).status_code

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(plan, cookies)) == [200, 200]
    for cookie in cookies.values():
        client.cookies.set("session", str(cookie))
        assert wait(client)["status"] == "done"
        client.cookies.clear()
    seen = [set(re.findall(r"run (i\d)\b", json.dumps(r))) for r in fakes.ai_requests]
    assert sorted(map(sorted, seen)) == [["i2"], ["i3"]]


def test_a_refused_connection_is_explained(client: TestClient, fakes: Fakes) -> None:
    synced(client)
    fakes.tokens.clear()
    client.post("/api/sync")
    job = wait(client)
    assert job["status"] == "failed" and "no longer accepts" in job["error"]
    assert "INTERVALS_API_KEY" not in job["hint"]
    assert client.get("/api/me").json()["activities"] > 30  # the old data is still there


# --- the spending cap -----------------------------------------------------------------


def test_spending_is_counted_and_capped(
    client: TestClient, fakes: Fakes, sql: Sql, set_limits: Callable[..., None]
) -> None:
    synced(client)
    ask(client, "How am I doing?")  # two calls at $0.02
    assert client.get("/api/me").json()["spent"] == pytest.approx(0.04)

    set_limits(person_monthly_usd="0.13")
    before = len(fakes.ai_requests)
    reply = client.post("/api/ask", json={"question": "Again?"})
    assert reply.status_code == 402 and "$0.13" in reply.json()["error"]
    assert client.post("/api/plan").status_code == 402
    assert len(fakes.ai_requests) == before
    assert sql("SELECT 1 FROM jobs WHERE status = 'running'") == []  # nothing left hanging


def test_the_cap_holds_for_the_whole_app_and_survives_deletion(
    client: TestClient, set_limits: Callable[..., None], sql: Sql
) -> None:
    synced(client)
    ask(client, "How am I doing?")
    client.post("/api/delete-account", json={"password": PASSWORD})
    assert sql("SELECT user_id, spent_usd FROM ai_spend")[0]["user_id"] is None
    synced(client)
    set_limits(app_monthly_usd="0.05")
    reply = client.post("/api/ask", json={"question": "Again?"})
    assert reply.status_code == 402 and "app has reached" in reply.json()["error"]


def test_simultaneous_requests_cannot_pass_the_cap_together(
    client: TestClient, services: Services, sql: Sql, set_limits: Callable[..., None]
) -> None:
    sign_up(client)
    user = sql("SELECT id FROM users")[0]["id"]
    set_limits(person_monthly_usd="1.00")

    def take(_n: int) -> bool:
        try:
            with services.pool.connection() as conn:
                spending.hold(
                    conn, services.settings, user, "chat", services.settings.answer_max_usd
                )
            return True
        except spending.SpendingCapReached:
            return False

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(take, range(12)))
    assert results.count(True) == 3  # 0.40 + 0.40 + the remaining 0.20
    assert sql("SELECT sum(held_usd) AS usd FROM ai_spend")[0]["usd"] == 1


def test_stopping_an_answer_counts_what_may_be_billed(
    client: TestClient, fakes: Fakes, sql: Sql
) -> None:
    synced(client)
    fakes.ai_delay = 5
    with ThreadPoolExecutor(1) as pool:
        answer = pool.submit(ask, client, "Slow question")
        while not fakes.ai_requests:
            time.sleep(0.05)
        client.post("/api/stop?chat=true")
        assert answer.result(timeout=20)[-1]["type"] == "stopped"
    row = sql("SELECT held_usd, spent_usd FROM ai_spend")[0]
    assert 0 < row["spent_usd"] <= row["held_usd"]
    assert sql("SELECT 1 FROM chats") == []


def test_a_refused_ai_call_costs_nothing(client: TestClient, fakes: Fakes, sql: Sql) -> None:
    synced(client)
    fakes.ai_status = 402
    last = ask(client, "Hello?")[-1]
    assert last["type"] == "error" and "isn't available" in last["message"]
    assert "OPENROUTER" not in json.dumps(last)
    assert sql("SELECT spent_usd FROM ai_spend")[0]["spent_usd"] == 0


# --- deletion -------------------------------------------------------------------------

OWNED = ("activities", "wellness_days", "plans", "chats", "chat_messages", "intervals_connections")


def _count(sql: Sql, table: str) -> int:
    return int(sql(f"SELECT count(*) AS n FROM {table}")[0]["n"])


def test_deleting_training_data(client: TestClient, fakes: Fakes, sql: Sql) -> None:
    synced(client)
    ask(client, "How am I doing?")
    client.post("/api/plan")
    wait(client)
    assert all(_count(sql, t) for t in OWNED)
    assert client.post("/api/delete-data", json={"password": "wrong"}).status_code == 400
    assert all(_count(sql, t) for t in OWNED)
    assert client.post("/api/delete-data", json={"password": PASSWORD}).status_code == 200
    assert not any(_count(sql, t) for t in OWNED)
    assert fakes.disconnected == ["i2"]
    assert client.get("/api/me").json()["email"] == ANNA


def test_deleting_the_account_leaves_nothing_personal(
    client: TestClient, services: Services, sql: Sql
) -> None:
    synced(client)
    ask(client, "How am I doing?")
    assert client.post("/api/delete-account", json={"password": PASSWORD}).status_code == 200
    assert client.get("/api/me").status_code == 401
    tables = [
        r["table_name"]
        for r in sql("SELECT table_name FROM information_schema.tables WHERE table_schema='public'")
    ]
    left = {t for t in tables if _count(sql, t)}
    assert left <= {"schema_migrations", "ai_spend", "auth_attempts"}
    assert ANNA not in str(sql("SELECT * FROM auth_attempts") + sql("SELECT * FROM ai_spend"))


def test_a_running_job_cannot_bring_deleted_data_back(
    client: TestClient, fakes: Fakes, services: Services, sql: Sql
) -> None:
    synced(client)
    fakes.ai_delay = 1.5
    client.post("/api/plan")
    while not fakes.ai_requests:
        time.sleep(0.05)
    client.post("/api/delete-data", json={"password": PASSWORD})
    services.runner.shutdown(timeout=15)
    assert not any(_count(sql, t) for t in OWNED)


def test_connecting_another_athlete_removes_the_first_ones_data(
    client: TestClient, fakes: Fakes, sql: Sql
) -> None:
    synced(client)
    fakes.next_athlete = "i9"
    connect(client)
    assert _count(sql, "activities") == 0


# --- jobs and pages -------------------------------------------------------------------


def test_one_job_at_a_time_and_stale_jobs_expire(client: TestClient, sql: Sql) -> None:
    sign_up(client)
    connect(client)
    user = sql("SELECT id FROM users")[0]["id"]
    sql("INSERT INTO jobs (user_id, kind) VALUES (%s, 'plan')", user)
    assert "still being worked on" in client.post("/api/sync").json()["error"]
    sql("UPDATE jobs SET heartbeat_at = now() - interval '5 minutes'")
    job = client.get("/api/job").json()
    assert job["status"] == "failed" and job["error"] == jobs.INTERRUPTED
    assert client.post("/api/sync").status_code == 200
    assert wait(client)["status"] == "done"


def test_pages_and_protection(client: TestClient) -> None:
    home = client.get("/")
    assert "script-src 'self'" in home.headers["content-security-policy"]
    assert "Test &lt;Operator&gt;" in client.get("/privacy").text
    for name in ("app.js", "drawing.js", "app.css"):
        assert client.get(f"/static/{name}").status_code == 200
    assert client.get("/static/..%2f..%2fapp.py").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/health").json() == {"ok": True}
    assert client.post("/api/login", content=b"x" * 70_000).status_code == 413


def test_errors_are_logged_without_personal_data(
    client: TestClient,
    sql: Sql,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    synced(client)

    def broken(conn: Any, user_id: Any, *_args: Any) -> None:
        # Postgres answers "Failing row contains (... every value ...)".
        conn.execute("UPDATE activities SET moving_time = NULL WHERE user_id = %s", (user_id,))

    monkeypatch.setattr("trailtraining.hosted.training.overview", broken)
    reply = client.get("/api/me")
    assert reply.status_code == 500 and reply.json() == {
        "error": "Something went wrong on our side."
    }
    assert "NotNullViolation" in caplog.text
    assert "run i2" not in caplog.text and "Failing row" not in caplog.text


def test_admin_commands(
    client: TestClient,
    env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from trailtraining.hosted import admin

    synced(client)
    ask(client, "How am I doing?")
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    def run(*args: str) -> str:
        monkeypatch.setattr("sys.argv", ["admin", *args])
        admin.main()
        return capsys.readouterr().out

    KeyRing(run("new-key").strip())
    assert run("reset-link", ANNA).startswith(f"{ORIGIN}/#reset=")
    assert "Re-encrypted 1" in run("reencrypt")
    assert "$0.0400" in run("spending")
    with pytest.raises(SystemExit):
        run("reset-link", "nobody@example.com")
