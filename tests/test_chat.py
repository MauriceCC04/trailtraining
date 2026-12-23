"""`trailtraining chat`: data rules, look-ups, conversation loop and the local window."""

from __future__ import annotations

import http.client
import json
import os
import threading
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from trailtraining.chat import engine, tools
from trailtraining.chat.data import TrainingView, load_view
from trailtraining.chat.server import ChatServer, full_weeks
from trailtraining.chat.store import ChatStore
from trailtraining.pipelines import intervals
from trailtraining.util.errors import ExternalServiceError

TODAY = date(2026, 12, 21)  # a Monday


def _activity(d: date, hours: float, **extra: Any) -> dict[str, Any]:
    return {
        "id": f"i{d:%Y%m%d}",
        "name": "Morning Run",
        "start_date_local": f"{d.isoformat()}T08:00:00",
        "type": "Run",
        "sport_type": "Run",
        "moving_time": hours * 3600,
        "distance": hours * 10_000,
        "total_elevation_gain": hours * 100,
        "average_heartrate": 150,
        "max_heartrate": 170,
        "source": "COROS",
        **extra,
    }


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path / "home"))
    for key in ("TRAILTRAINING_PRIMARY_GOAL", "TRAILTRAINING_LIFESTYLE_NOTES"):
        monkeypatch.delenv(key, raising=False)
    processing, prompting = tmp_path / "processing", tmp_path / "prompting"
    processing.mkdir()
    prompting.mkdir()
    activities = [_activity(TODAY - timedelta(days=i), 1.0) for i in range(84, 0, -2)]
    activities.append(
        _activity(date(2026, 10, 31), 3.7, id="race", name="Big climb", total_elevation_gain=1667)
    )
    (processing / intervals.ACTIVITIES_FILE).write_text(
        json.dumps({"activities": activities, "from_strava": 0})
    )
    (processing / "filtered_sleep.json").write_text(
        json.dumps(
            [
                {
                    "calendarDate": (TODAY - timedelta(days=i)).isoformat(),
                    "sleepTimeSeconds": 28_800,
                    "restingHeartRate": 50,
                    "avgOvernightHrv": -1,
                }
                for i in range(30, -1, -1)
            ]
        )
    )
    return processing, prompting


@pytest.fixture
def view(folders: tuple[Path, Path]) -> TrainingView:
    return load_view(*folders, today=TODAY)


def _run(view: TrainingView, tool_name: str, **args: Any) -> dict[str, Any]:
    result = json.loads(tools.run_tool(view, tool_name, args))
    assert isinstance(result, dict)
    return result


# --- Strava data stays out ------------------------------------------------------


def test_strava_data_never_reaches_the_ai(folders: tuple[Path, Path]) -> None:
    processing, prompting = folders
    secret = "SECRET-STRAVA-RUN"
    strava_run = _activity(TODAY - timedelta(days=1), 9.0, id="s1", name=secret, source="STRAVA")
    saved = json.loads((processing / intervals.ACTIVITIES_FILE).read_text())
    saved["activities"].append(strava_run)
    (processing / intervals.ACTIVITIES_FILE).write_text(json.dumps(saved))
    (processing / "strava_activities.json").write_text(json.dumps([strava_run]))
    (prompting / "combined_summary.json").write_text(
        json.dumps([{"date": "2026-12-20", "sleep": None, "activities": [strava_run]}])
    )
    (prompting / "coach_brief_training-plan.json").write_text(
        json.dumps(
            {
                "meta": {"plan_start": "2026-12-22"},
                "snapshot": {"notes": secret},
                "readiness": {"rationale": secret},
                "plan": {
                    "days": [
                        {
                            "date": "2026-12-22",
                            "session_type": "easy",
                            "duration_minutes": 60,
                            "title": "Easy run",
                            "workout": "60 min easy",
                            "purpose": secret,
                        }
                    ]
                },
            }
        )
    )
    view = load_view(processing, prompting, today=TODAY)
    span = {"start": "2026-09-01", "end": "2026-12-31"}
    both = {
        "a_start": "2026-10-01",
        "a_end": "2026-10-31",
        "b_start": "2026-12-01",
        "b_end": "2026-12-31",
    }
    sent = engine.instructions(view)
    for tool in tools.TOOLS:
        args = both if tool.name == "compare_periods" else span
        args = {k: v for k, v in args.items() if k in tool.parameters["properties"]}
        result = tools.run_tool(view, tool.name, args)
        assert '"error"' not in result, (tool.name, result)
        sent += result
    assert secret not in sent
    assert "Easy run" in sent


def test_intervals_activities_skip_strava_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        _activity(date(2026, 12, 1), 1.0),
        {"id": "s9", "start_date_local": "2026-12-02T08:00:00", "source": "STRAVA", "_note": "x"},
        {"id": "s8", "_note": "STRAVA activities are not available via the API"},
    ]
    asked: list[dict[str, str]] = []

    def reply(*_a: Any, params: dict[str, str], **_kw: Any) -> Any:
        asked.append(params)
        return SimpleNamespace(json=lambda: rows, status_code=200, text="")

    monkeypatch.setattr(intervals, "_request_with_retry", reply)
    monkeypatch.setenv("INTERVALS_API_KEY", "k")
    kept, from_strava = intervals.fetch_activities("2026-01-01", "2026-12-21")
    assert [a["id"] for a in kept] == ["i20261201"] and from_strava == 2
    assert len(asked) == 2 and asked[-1]["newest"] == "2026-12-21T23:59:59"


def test_activity_errors_dont_lose_sleep_data(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_a: Any) -> Any:
        raise ExternalServiceError("no")

    monkeypatch.setattr(intervals, "fetch_activities", fail)
    intervals.save_activities("2026-12-21")  # only warns


def test_without_allowed_activities_the_chat_says_how_to_add_them(
    folders: tuple[Path, Path],
) -> None:
    processing, prompting = folders
    (processing / intervals.ACTIVITIES_FILE).unlink()
    view = load_view(processing, prompting, today=TODAY)
    assert "Intervals.icu" in view.notice()
    status = _run(view, "training_status")
    assert "Intervals.icu" in status["unavailable"] and "readiness" not in status
    assert status["last_7_days_recovery"]["avg_sleep_h"] == 8.0
    assert _run(view, "sleep_and_recovery", start="2026-12-15", end="2026-12-21")[
        "nights_with_data"
    ]


# --- look-ups -------------------------------------------------------------------


def test_totals_and_comparisons_are_calculated_by_the_app(view: TrainingView) -> None:
    out = _run(view, "summarize_period", start="2026-12-07", end="2026-12-20")
    assert out["sessions"] == 7 and out["hours"] == 7.0 and out["avg_hours_per_week"] == 3.5
    assert [w["hours"] for w in out["by_week"]] == [4.0, 3.0]
    cmp = _run(
        view,
        "compare_periods",
        a_start="2026-10-26",
        a_end="2026-11-01",
        b_start="2026-12-14",
        b_end="2026-12-20",
    )
    change = cmp["change_from_a_to_b"]["avg_hours_per_week"]
    assert change["b_minus_a"] < 0 and cmp["recovery"]["b"]["avg_resting_hr"] == 50


def test_listing_sorts_filters_and_limits(view: TrainingView) -> None:
    out = _run(
        view, "list_activities", start="2026-10-01", end="2026-12-21", sort_by="climb", limit=1
    )
    top = out["activities"][0]
    assert (top["name"], top["climb_m"], out["shown"]) == ("Big climb", 1667, 1)
    assert out["matching"] > 20
    assert not _run(view, "list_activities", start="2026-10-01", end="2026-12-21", sport="swim")[
        "matching"
    ]


def test_bad_requests_go_back_to_the_ai_as_errors(view: TrainingView) -> None:
    assert "date like" in _run(view, "summarize_period", start="last week", end="x")["error"]
    assert "after" in _run(view, "summarize_period", start="2026-12-02", end="2026-12-01")["error"]
    assert "Unknown tool" in _run(view, "rm_rf")["error"]


def test_plan_next_to_history(folders: tuple[Path, Path]) -> None:
    days = [
        {
            "date": (TODAY + timedelta(days=i - 2)).isoformat(),
            "session_type": "easy",
            "duration_minutes": 60,
            "is_hard_day": i == 3,
            "title": "Run",
            "workout": "same again",
        }
        for i in range(14)
    ]
    (folders[1] / "coach_brief_training-plan.json").write_text(
        json.dumps({"meta": {}, "plan": {"days": days}})
    )
    view = load_view(*folders, today=TODAY)
    out = _run(view, "plan_compared_with_history")
    assert [w["hours"] for w in out["planned_weeks"]] == [7.0, 7.0]
    assert out["different_sessions_planned"] == 1
    assert out["biggest_climbing_days"][0]["climb_m"] == 1667
    plan = _run(view, "current_plan")
    assert plan["days"][0]["what_happened"] == "done" and "what_happened" not in plan["days"][2]


# --- conversation ---------------------------------------------------------------


def _text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="response.output_text.delta", delta=text)


def _end(*calls: tuple[str, str], cost: float = 0.01) -> SimpleNamespace:
    output = [
        SimpleNamespace(type="function_call", call_id=f"c{i}", name=n, arguments=a)
        for i, (n, a) in enumerate(calls)
    ]
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cost=cost)
    return SimpleNamespace(
        type="response.completed", response=SimpleNamespace(output=output, usage=usage)
    )


class FakeClient:
    def __init__(self, *rounds: list[Any]) -> None:
        self.rounds = list(rounds)
        self.requests: list[dict[str, Any]] = []
        self.responses = self

    def create(self, **kwargs: Any) -> Iterator[Any]:
        self.requests.append({**kwargs, "input": list(kwargs["input"])})
        return iter(self.rounds.pop(0) if len(self.rounds) > 1 else self.rounds[0])


def test_the_ai_looks_things_up_then_answers(view: TrainingView) -> None:
    period = '{"start":"2026-12-07","end":"2026-12-20"}'
    client = FakeClient(
        [_end(("summarize_period", period))], [_text("You ran "), _text("7 hours."), _end()]
    )
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    events = list(engine.ask(client, view, history, "How much did I run?", model="m"))
    assert [e["type"] for e in events] == ["lookup", "delta", "delta", "done"]
    assert events[-1]["text"] == "You ran 7 hours." and events[-1]["cost_usd"] == pytest.approx(
        0.02
    )
    assert events[-1]["lookups"] == ["totals, 7 Dec to 20 Dec 2026"]
    second = client.requests[1]["input"]
    assert [m.get("role") or m["type"] for m in second] == [
        "user",
        "assistant",
        "user",
        "function_call",
        "function_call_output",
    ]
    assert json.loads(second[-1]["output"])["hours"] == 7.0


def test_look_ups_are_limited(view: TrainingView) -> None:
    client = FakeClient([_text("hm "), _end(("goals", "{}"))])
    events = list(engine.ask(client, view, [], "?", model="m"))
    assert len(client.requests) == engine.MAX_ROUNDS and events[-1]["type"] == "done"
    assert [r["tool_choice"] for r in client.requests][-2:] == ["auto", "none"]


def test_broken_arguments_and_failures_are_survivable(
    view: TrainingView, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any) -> str:
        raise RuntimeError("bug")

    monkeypatch.setattr(engine, "run_tool", boom)
    client = FakeClient([_end(("goals", "not json"), ("goals", "{}"))], [_text("Sorry"), _end()])
    assert list(engine.ask(client, view, [], "?", model="m"))[-1]["text"] == "Sorry"
    outputs = [i["output"] for i in client.requests[1]["input"] if "output" in i]
    assert "valid JSON" in outputs[0] and "failed" in outputs[1]


@pytest.mark.parametrize(
    "events", [[], [_end()], [SimpleNamespace(type="response.failed", response=None)]]
)
def test_empty_or_failed_answers_are_errors(view: TrainingView, events: list[Any]) -> None:
    with pytest.raises(ExternalServiceError):
        list(engine.ask(FakeClient(events), view, [], "?", model="m"))


def test_provider_errors_say_what_to_do(view: TrainingView) -> None:
    class Broke(Exception):
        status_code = 402

    class Client:
        def create(self, **_kw: Any) -> Any:
            raise Broke("no money")

    client = Client()
    with pytest.raises(ExternalServiceError) as err:
        list(engine.ask(SimpleNamespace(responses=client), view, [], "?", model="m"))
    assert "credit" in (err.value.hint or "")


def test_history_is_trimmed_to_recent_questions() -> None:
    old = [
        {"role": r, "content": f"{r}{i}" + "x" * 5000}
        for i in range(30)
        for r in ("user", "assistant")
    ]
    kept = engine.trim_history(old)
    assert kept[0]["role"] == "user" and kept[-1]["content"].startswith("assistant29")
    assert sum(len(m["content"]) for m in kept) <= engine.MAX_HISTORY_CHARS


# --- saved chats and the window -------------------------------------------------


def test_chats_are_private_files_and_ids_cant_escape(tmp_path: Path) -> None:
    store = ChatStore(tmp_path / "chats")
    chat_id = store.new_id()
    store.add(chat_id, "A question", "An answer", [])
    store.add(chat_id, "Another", "More", ["x"])
    chat = store.load(chat_id)
    assert chat and len(chat["messages"]) == 4 and chat["title"] == "A question"
    path = tmp_path / "chats" / f"{chat_id}.json"
    assert os.name == "nt" or path.stat().st_mode & 0o077 == 0
    outside = tmp_path / "keep.json"
    outside.write_text('{"messages": []}')
    assert store.load("../keep") is None
    store.delete("../keep")
    assert outside.exists()
    store.delete(chat_id)
    assert store.list() == []


@pytest.fixture
def window(view: TrainingView, tmp_path: Path) -> Iterator[ChatServer]:
    server = ChatServer(
        who="me",
        load=lambda: view,
        store=ChatStore(tmp_path / "chats"),
        make_client=lambda: FakeClient([_text("Hello"), _end()]),
        ports=(0,),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.httpd.shutdown()
    server.close()


def _call(
    server: ChatServer, method: str, path: str, body: Any = None, **headers: str
) -> tuple[int, str, dict[str, str]]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    conn.request(
        method, path, body=None if body is None else json.dumps(body), headers=dict(headers)
    )
    resp = conn.getresponse()
    return resp.status, resp.read().decode(), dict(resp.getheaders())


def test_window_needs_the_key_and_our_host(window: ChatServer) -> None:
    key = {"X-Key": window.key}
    assert _call(window, "GET", "/api/state")[0] == 403
    assert _call(window, "GET", "/api/state", **{"X-Key": "wrong"})[0] == 403
    assert _call(window, "GET", "/api/state", Host="evil.example", **key)[0] == 403
    assert _call(window, "POST", "/api/ask", {"question": "hi"})[0] == 403
    status, page, headers = _call(window, "GET", "/")
    assert status == 200 and window.key not in page and "__NONCE__" not in page
    assert "default-src 'none'" in headers["Content-Security-Policy"]


def test_window_answers_and_remembers(window: ChatServer) -> None:
    key = {"X-Key": window.key}
    state = json.loads(_call(window, "GET", "/api/state", **key)[1])
    assert state["who"] == "me" and state["through"] == "Data up to 21 December 2026"
    assert len(state["weeks"]) >= 11 and state["suggestions"] and state["chats"] == []
    _status, text, _ = _call(window, "POST", "/api/ask", {"question": "hi"}, **key)
    done = json.loads(text.splitlines()[-1])
    assert done["type"] == "done" and done["chats"][0]["title"] == "hi"
    follow = {"question": "why?", "chat_id": done["chat_id"]}
    _call(window, "POST", "/api/ask", follow, **key)
    chat = json.loads(_call(window, "GET", f"/api/chat?id={done['chat_id']}", **key)[1])
    assert [m["content"] for m in chat["messages"]] == ["hi", "Hello", "why?", "Hello"]
    assert _call(window, "POST", "/api/ask", {"question": " "}, **key)[0] == 404
    assert _call(window, "POST", "/api/ask", ["x"], **key)[0] == 400
    _call(window, "POST", "/api/delete", {"chat_id": done["chat_id"]}, **key)
    assert _call(window, "GET", f"/api/chat?id={done['chat_id']}", **key)[0] == 404


def test_window_shows_errors_in_the_chat(
    window: ChatServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(window, "make_client", lambda: FakeClient([]))
    _status, text, _ = _call(
        window, "POST", "/api/ask", {"question": "hi"}, **{"X-Key": window.key}
    )
    event = json.loads(text.splitlines()[-1])
    assert event["type"] == "error" and event["message"]
    assert window.store.list() == []


def test_ridge_has_full_weeks_only(view: TrainingView) -> None:
    weeks = full_weeks(view)
    assert weeks[-1]["label"] == "14 December"
