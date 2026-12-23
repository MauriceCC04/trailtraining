"""Serves the chat window on this computer only.

Any website open in the browser can send requests to 127.0.0.1, so every call needs a
random key from the link (kept in the #fragment, which browsers never send or log), and
the Host header must be ours (stops DNS rebinding).
"""

from __future__ import annotations

import hmac
import json
import logging
import secrets
from collections.abc import Callable
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from trailtraining.chat.data import TrainingView
from trailtraining.chat.engine import ask, chat_model
from trailtraining.chat.page import PAGE
from trailtraining.chat.store import ChatStore
from trailtraining.util.errors import ConfigError, TrailTrainingError

log = logging.getLogger(__name__)

PORTS = (8790, 8791, 8792, 0)
MAX_BODY = 64_000
RIDGE_WEEKS = 26


class _Server(ThreadingHTTPServer):
    daemon_threads = True


def full_weeks(view: TrainingView, count: int = RIDGE_WEEKS) -> list[dict[str, Any]]:
    """Hours per finished week, for the drawing at the top of an empty chat."""
    span = view.activity_range
    if span is None:
        return []
    monday = view.today - timedelta(days=view.today.weekday())
    first = max(monday - timedelta(weeks=count), date.fromisoformat(span[0]))
    first -= timedelta(days=first.weekday())
    hours: dict[date, float] = {}
    for day in view.combined:
        d = date.fromisoformat(day["date"])
        week = d - timedelta(days=d.weekday())
        if first <= week < monday:
            hours[week] = hours.get(week, 0.0) + sum(
                float(a.get("moving_time") or 0) / 3600 for a in day["activities"]
            )
    out = []
    week = first
    while week < monday:
        label = f"{week.day} {week:%B}"
        out.append({"label": label, "hours": round(hours.get(week, 0.0), 1)})
        week += timedelta(days=7)
    return out


def suggestions(view: TrainingView) -> list[str]:
    from trailtraining.goal import active_goals

    out = []
    if view.activities:
        out += [
            "How do my last four weeks compare with the four before?",
            "What were my hardest climbing days this year, and how did I recover?",
        ]
    if view.plan and view.activities:
        out.append("Is my plan harder than what I already do, or just more of the same?")
    elif view.plan:
        out.append("What is my plan for this week, and how should I fuel it?")
    if active_goals(view.today):
        out.append("What should I work on most for my goal?")
    if any(d.get("sleep") for d in view.combined):
        out.append("How have my sleep and resting heart rate changed this month?")
    return out or ["What do you need from me before you can answer questions?"]


class ChatServer:
    def __init__(
        self,
        *,
        who: str,
        load: Callable[[], TrainingView],
        store: ChatStore,
        make_client: Callable[[], Any],
        ports: tuple[int, ...] = PORTS,
    ) -> None:
        self.who = who
        self.load = load
        self.store = store
        self.make_client = make_client
        self.key = secrets.token_urlsafe(24)
        self.httpd = self._bind(ports)
        self.port = int(self.httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/#{self.key}"

    def _bind(self, ports: tuple[int, ...]) -> _Server:
        handler = _handler(self)
        for port in ports:
            try:
                return _Server(("127.0.0.1", port), handler)
            except OSError:
                continue
        raise ConfigError(message="No free port for the chat window.", hint="Close other chats.")

    def serve_forever(self) -> None:
        self.httpd.serve_forever(poll_interval=0.3)

    def close(self) -> None:
        self.httpd.server_close()

    def state(self) -> dict[str, Any]:
        view = self.load()
        last = view.combined[-1]["date"] if view.combined else None
        if last:
            d = date.fromisoformat(last)
            through = f"Data up to {d.day} {d:%B %Y}"
        else:
            through = "No data yet"
        return {
            "who": self.who,
            "through": through,
            "model": chat_model(),
            "notice": view.notice(),
            "weeks": full_weeks(view),
            "suggestions": suggestions(view),
            "chats": self.store.list(),
        }


def _handler(server: ChatServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "TrailTraining"
        sys_version = ""

        # -- checks ------------------------------------------------------------

        def _own_host(self) -> bool:
            allowed = {f"127.0.0.1:{server.port}", f"localhost:{server.port}"}
            return (self.headers.get("Host") or "") in allowed

        def _allowed(self) -> bool:
            given = (self.headers.get("X-Key") or "").encode()
            if self._own_host() and hmac.compare_digest(given, server.key.encode()):
                return True
            self._json(403, {"error": "forbidden"})
            return False

        # -- replies -----------------------------------------------------------

        def _headers(self, status: int, content_type: str, length: Optional[int]) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")

        def _json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._headers(status, "application/json; charset=utf-8", len(body))
            self.end_headers()
            self.wfile.write(body)

        # -- routes ------------------------------------------------------------

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/" and self._own_host():
                nonce = secrets.token_urlsafe(16)
                body = PAGE.replace("__NONCE__", nonce).encode("utf-8")
                self._headers(200, "text/html; charset=utf-8", len(body))
                self.send_header(
                    "Content-Security-Policy",
                    f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                    "connect-src 'self'; base-uri 'none'; form-action 'none'; "
                    "frame-ancestors 'none'",
                )
                self.end_headers()
                self.wfile.write(body)
                return
            if not self._allowed():
                return
            if url.path == "/api/state":
                try:
                    self._json(200, server.state())
                except Exception:
                    log.exception("Could not load the chat's data")
                    self._json(500, {"error": "state"})
            elif url.path == "/api/chat":
                chat = server.store.load((parse_qs(url.query).get("id") or [""])[0])
                self._json(200 if chat else 404, chat or {"error": "not found"})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._allowed():
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    raise ValueError
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                self.close_connection = True
                self._json(400, {"error": "bad request"})
                return
            if self.path == "/api/delete":
                server.store.delete(str(body.get("chat_id") or ""))
                self._json(200, {"ok": True})
            elif self.path == "/api/ask" and str(body.get("question") or "").strip():
                self._ask(str(body["question"]).strip(), str(body.get("chat_id") or ""))
            else:
                self._json(404, {"error": "not found"})

        def _ask(self, question: str, chat_id: str) -> None:
            """One JSON object per line, sent as things happen."""
            self._headers(200, "application/x-ndjson; charset=utf-8", None)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def send(event: dict[str, Any]) -> None:
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()

            chat = server.store.load(chat_id)
            if chat is None:
                chat_id = server.store.new_id()
            history = chat["messages"] if chat else []
            try:
                for event in ask(server.make_client(), server.load(), history, question):
                    if event["type"] == "done":
                        server.store.add(chat_id, question, event["text"], event["lookups"])
                        event = {**event, "chat_id": chat_id, "chats": server.store.list()}
                    send(event)
            except (TimeoutError, BrokenPipeError, ConnectionResetError):
                log.debug("The person stopped the answer")
            except TrailTrainingError as err:
                self._fail(send, err.message, err.hint or "")
            except Exception as err:
                log.exception("The chat answer failed")
                self._fail(send, "Something went wrong while answering.", type(err).__name__)

        def _fail(self, send: Callable[[dict[str, Any]], None], message: str, hint: str) -> None:
            try:
                send({"type": "error", "message": message, "hint": hint})
            except OSError:
                log.debug("The window was closed before the error could be shown")

        def log_message(self, format: str, *args: Any) -> None:
            log.debug("chat: " + format, *args)

    return Handler
