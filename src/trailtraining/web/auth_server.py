"""Tiny local HTTP server that receives an OAuth redirect.

Uses only the standard library so a failure to bind the port is reported
immediately (instead of a background thread dying while the CLI keeps
waiting), and so the callback path, ``state`` and ``error`` parameters can be
checked.
"""

from __future__ import annotations

import errno
import html
import logging
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from trailtraining.util.errors import ConfigError, ExternalServiceError

logger = logging.getLogger(__name__)

_PAGE = (
    "<!doctype html><html><head><meta charset='utf-8'><title>TrailTraining</title></head>"
    "<body style='font-family:system-ui,sans-serif;max-width:32rem;margin:4rem auto'>"
    "<h2>{title}</h2><p>{body}</p></body></html>"
)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class AuthCallbackServer:
    """Serve one OAuth callback on ``http://<host>:<port><path>``."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5000,
        path: str = "/authorization",
        *,
        expected_state: Optional[str] = None,
        service_name: str = "Strava",
    ) -> None:
        self.host = host
        self.port = port
        self.path = path or "/"
        self.expected_state = expected_state
        self.service_name = service_name
        self.code: Optional[str] = None
        self.scope: Optional[str] = None
        self.error: Optional[str] = None
        self._done = threading.Event()
        self._httpd: Optional[_Server] = None
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        handler = self._make_handler()
        server_cls = _Server
        if ":" in self.host:

            class _Server6(_Server):
                address_family = socket.AF_INET6

            server_cls = _Server6

        try:
            self._httpd = server_cls((self.host, self.port), handler)
        except OSError as err:
            raise ConfigError(
                message=(
                    f"Could not start the local sign-in server on {self.host}:{self.port} "
                    f"({err.strerror or err})."
                ),
                hint=self._bind_hint(err),
            ) from err

        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        logger.info("Auth server listening on http://%s:%s%s", self.host, self.port, self.path)

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def __enter__(self) -> AuthCallbackServer:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- waiting -----------------------------------------------------------

    def wait_for_code(self, timeout: Optional[float] = 300.0) -> str:
        deadline = time.monotonic() + timeout if timeout else None
        while not self._done.is_set():
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise ExternalServiceError(
                    message=f"Timed out waiting for {self.service_name} authorization.",
                    hint=(
                        "Open the printed URL in your browser and approve access, then rerun. "
                        "If the browser showed a connection error, check that the redirect "
                        "URI in your profile matches your Strava app settings."
                    ),
                )
            # Short waits keep Ctrl+C responsive.
            self._done.wait(0.5 if remaining is None else min(0.5, remaining))

        if self.error:
            raise ExternalServiceError(
                message=f"{self.service_name} authorization failed: {self.error}",
                hint="Click 'Authorize' on the Strava page next time.",
            )
        assert self.code is not None
        return self.code

    # -- internals ---------------------------------------------------------

    def _bind_hint(self, err: OSError) -> str:
        if err.errno == errno.EADDRINUSE:
            hint = (
                f"Port {self.port} is already in use. Pick a free port by changing "
                f"STRAVA_REDIRECT_URI in your profile (for example "
                f"http://127.0.0.1:8765{self.path}). Strava only checks the domain, "
                "so no change is needed in the Strava app settings."
            )
            if sys.platform == "darwin" and self.port == 5000:
                hint += (
                    " On macOS, port 5000 is usually taken by AirPlay Receiver "
                    "(System Settings > General > AirDrop & Handoff)."
                )
            return hint
        return "Check STRAVA_REDIRECT_URI in your profile."

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path.rstrip("/") != server.path.rstrip("/"):
                    self._reply(404, "Not found", "This is the TrailTraining sign-in helper.")
                    return

                params = parse_qs(parsed.query)

                def first(key: str) -> Optional[str]:
                    values = params.get(key)
                    return values[0] if values else None

                error = first("error")
                code = first("code")
                state = first("state")

                if error:
                    server.error = error
                    server._done.set()
                    self._reply(
                        400,
                        "Authorization was not granted",
                        f"{server.service_name} returned: {html.escape(error)}. "
                        "You can close this window and rerun the command.",
                    )
                    return

                if not code:
                    self._reply(400, "No authorization code", "You can close this window.")
                    return

                if server.expected_state is not None and state != server.expected_state:
                    # Ignore: stale tab or forged request. Keep waiting for the real one.
                    self._reply(
                        400,
                        "Sign-in link expired",
                        "This response does not match the current sign-in attempt. "
                        "Use the URL printed most recently in your terminal.",
                    )
                    return

                server.code = code
                server.scope = first("scope")
                server._done.set()
                self._reply(
                    200,
                    "Authorization successful",
                    "You can close this window and return to the terminal.",
                )

            def _reply(self, status: int, title: str, body: str) -> None:
                payload = _PAGE.format(title=html.escape(title), body=body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("auth server: " + format, *args)

        return Handler
