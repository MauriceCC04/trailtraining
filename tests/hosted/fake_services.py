"""Stand-ins for Intervals.icu and OpenRouter on localhost, for tests and local try-outs.

`python -m tests.hosted.fake_services` runs them on port 8099; see the README.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlencode, urlparse

DEMO_PLAN = Path(__file__).parents[2] / "demo" / "plans" / "coach_brief_training-plan.json"
API_KEY = "owner-key-12345"
STRAVA_NAME = "SECRET-STRAVA-RUN"
CODE = "good-code"


def activity(athlete: str, day: date, **extra: Any) -> dict[str, Any]:
    long_run = day.weekday() == 6
    hours = (1.8 if long_run else 0.9) * (0.75 if day.isocalendar().week % 4 == 0 else 1)
    return {
        "id": f"{athlete}-{day:%Y%m%d}",
        "name": f"{'Long trail run' if long_run else 'Easy run'} {athlete}",
        "start_date": f"{day.isoformat()}T07:00:00Z",
        "start_date_local": f"{day.isoformat()}T08:00:00",
        "type": "TrailRun" if long_run else "Run",
        "moving_time": round(hours * 3600),
        "elapsed_time": round(hours * 3700),
        "distance": hours * 9500,
        "total_elevation_gain": hours * (420 if long_run else 60),
        "average_heartrate": 148 if long_run else 139,
        "max_heartrate": 172,
        "source": "GARMIN_CONNECT",
        "device_name": "Garmin Fenix 8",
        **extra,
    }


@dataclass
class Fakes:
    """What the fake services know, and what they were asked."""

    today: date = field(default_factory=date.today)
    weeks: int = 30
    tokens: dict[str, str] = field(default_factory=lambda: {API_KEY: "i1"})  # secret -> athlete
    next_athlete: str = "i2"
    challenges: dict[str, str] = field(default_factory=dict)
    disconnected: list[str] = field(default_factory=list)
    ai_requests: list[dict[str, Any]] = field(default_factory=list)
    cost: float = 0.02
    ai_delay: float = 0.0
    ai_status: int = 200
    url: str = ""

    def activities(self, athlete: str) -> list[dict[str, Any]]:
        days = [self.today - timedelta(days=i) for i in range(1, self.weeks * 7)]
        rows = [activity(athlete, d) for d in days if d.weekday() in (1, 3, 5, 6)]
        hidden = activity(athlete, days[1], id="s1", name=STRAVA_NAME, source="STRAVA")
        return [*rows, hidden]

    def wellness(self) -> list[dict[str, Any]]:
        return [
            {
                "id": (self.today - timedelta(days=i)).isoformat(),
                "sleepSecs": 27_000 + (i % 5) * 900,
                "restingHR": 48 + i % 4,
                "hrv": 60 + i % 7,
                "weight": 68.5,
            }
            for i in range(60)
        ]


def _stream(events: list[dict[str, Any]], delay: float) -> Iterator[bytes]:
    for e in events:
        time.sleep(delay)
        yield f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode()


def _handler(state: Fakes) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _athlete(self) -> Optional[str]:
            import base64

            kind, _, value = (self.headers.get("Authorization") or "").partition(" ")
            if kind == "Basic":
                value = base64.b64decode(value).decode().partition(":")[2]
            return state.tokens.get(value)

        def _body(self) -> bytes:
            return self.rfile.read(int(self.headers.get("Content-Length") or 0))

        def do_GET(self) -> None:
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/oauth/authorize":  # approves at once
                state.challenges[CODE] = query["code_challenge"]
                back = urlencode({"code": CODE, "state": query["state"]})
                self.send_response(302)
                self.send_header("Location", f"{query['redirect_uri']}?{back}")
                self.end_headers()
                return
            athlete = self._athlete()
            if athlete is None:
                self._json(401, {"error": "unauthorized"})
            elif url.path == "/api/v1/athlete/0":
                self._json(200, {"id": athlete, "name": f"Runner {athlete}"})
            elif url.path == "/api/v1/athlete/0/wellness":
                rows = state.wellness()
                self._json(200, [r for r in rows if query["oldest"] <= r["id"] <= query["newest"]])
            elif url.path == "/api/v1/athlete/0/activities":
                rows = state.activities(athlete)
                first, last = query["oldest"], query["newest"]
                self._json(200, [r for r in rows if first <= r["start_date_local"] <= last])
            elif url.path.endswith("/streams.json"):
                heart = [130 + i % 30 for i in range(1800)]
                self._json(
                    200,
                    [
                        {"type": "time", "data": list(range(1800))},
                        {"type": "heartrate", "data": heart},
                    ],
                )
            else:
                self._json(404, {"error": self.path})

        def do_DELETE(self) -> None:
            state.disconnected.append(self._athlete() or "?")
            self._json(200, {})

        def do_POST(self) -> None:
            raw = self._body()
            if self.path == "/api/oauth/token":
                self._token({k: v[0] for k, v in parse_qs(raw.decode()).items()})
            elif self.path == "/ai/responses":
                self._ai(json.loads(raw))
            else:
                self._json(404, {"error": self.path})

        def _token(self, form: dict[str, str]) -> None:
            import base64
            import hashlib

            digest = hashlib.sha256(form.get("code_verifier", "").encode()).digest()
            expected = base64.urlsafe_b64encode(digest).decode().rstrip("=")
            if state.challenges.pop(form.get("code", ""), None) != expected:
                self._json(400, {"error": "invalid_grant"})
                return
            token = f"oauth-token-{state.next_athlete}"
            state.tokens[token] = state.next_athlete
            athlete = {"id": state.next_athlete, "name": f"Runner {state.next_athlete}"}
            self._json(
                200,
                {
                    "token_type": "Bearer",
                    "access_token": token,
                    "scope": "ACTIVITY:READ,WELLNESS:READ",
                    "athlete": athlete,
                },
            )

        def _ai(self, body: dict[str, Any]) -> None:
            state.ai_requests.append(body)
            if state.ai_status != 200:
                self._json(state.ai_status, {"error": {"message": "refused"}})
                return
            usage = {
                "input_tokens": 1000,
                "output_tokens": 500,
                "total_tokens": 1500,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
                "cost": state.cost,
            }
            if not body.get("stream"):
                time.sleep(state.ai_delay)
                self._json(200, _response([_message(DEMO_PLAN.read_text())], usage))
                return
            output: list[dict[str, Any]]
            events: list[dict[str, Any]]
            asked = any(i.get("type") == "function_call_output" for i in body["input"])
            if asked:
                parts = [
                    "You trained **4 times a week** on average. ",
                    "Your long runs are steady.\n\n",
                    "| Weeks | Hours |\n|---|---|\n| Last four | 17.2 |\n| Before | 18.4 |",
                ]
                events = [{"type": "response.output_text.delta", "delta": p} for p in parts]
                output = [_message("".join(parts))]
            else:
                start = (state.today - timedelta(days=28)).isoformat()
                arguments = json.dumps({"start": start, "end": state.today.isoformat()})
                events = []
                output = [
                    {
                        "type": "function_call",
                        "id": "fc1",
                        "call_id": "c1",
                        "name": "summarize_period",
                        "arguments": arguments,
                        "status": "completed",
                    }
                ]
            events.append({"type": "response.completed", "response": _response(output, usage)})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for chunk in _stream(events, state.ai_delay):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def _message(text: str) -> dict[str, Any]:
    part = {"type": "output_text", "text": text, "annotations": []}
    return {
        "type": "message",
        "id": "m1",
        "role": "assistant",
        "status": "completed",
        "content": [part],
    }


def _response(output: list[dict[str, Any]], usage: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "r1",
        "object": "response",
        "created_at": 0,
        "model": "fake",
        "status": "completed",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": usage,
    }


def serve(state: Fakes, port: int = 0, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), _handler(state))
    server.daemon_threads = True
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    serve(Fakes(ai_delay=0.4), 8099, "0.0.0.0")
    print("Fake Intervals.icu and AI on port 8099. Ctrl+C stops them.")
    threading.Event().wait()
