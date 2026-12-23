"""Starts workers, follows them, and saves what they return.

Work belongs to a job, not to a web request: when a phone locks or a tab closes, the job
goes on and its result is there afterwards. The jobs table is the shared truth, so a job
can be followed or stopped from any server.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal, Optional
from uuid import UUID

from psycopg.errors import UniqueViolation

from trailtraining.hosted import connection, spending, training
from trailtraining.hosted.accounts import AccountError, User
from trailtraining.hosted.db import Conn, Pool
from trailtraining.hosted.safe_log import for_the_log
from trailtraining.hosted.security import KeyRing
from trailtraining.hosted.settings import HostedSettings

log = logging.getLogger(__name__)

Kind = Literal["sync", "plan", "chat"]
Event = dict[str, Any]

TIME_LIMIT = {"sync": 15 * 60, "plan": 20 * 60, "chat": 5 * 60}  # seconds
TICK = 2.0
STALE_SECONDS = 90
FRESH_MINUTES = 60  # a plan updates the data first when it is older than this
KEEPALIVE_SECONDS = 10.0
INTERRUPTED = "This was interrupted. Please try again."

# The worker gets nothing else from the server's environment: no database, no keys.
_PASSED_ON = ("PATH", "LANG", "LC_ALL", "PYTHONPATH", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE",
              "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy")  # fmt: skip


class Busy(AccountError):
    pass


@dataclass
class Job:
    id: UUID
    user: User
    kind: Kind
    request: dict[str, Any]
    held: Optional[spending.Hold]
    question: str = ""
    chat_id: Optional[UUID] = None
    events: queue.SimpleQueue[Optional[Event]] = field(default_factory=queue.SimpleQueue)

    def follow(self) -> Iterator[Optional[Event]]:
        """Events until the job ends; None means nothing happened for a while."""
        while True:
            try:
                event = self.events.get(timeout=KEEPALIVE_SECONDS)
            except queue.Empty:
                yield None
                continue
            if event is None:
                return
            yield event


def expire_stale(conn: Conn, user_id: UUID) -> None:
    """A server that stopped can't finish its jobs, so don't let them block new ones."""
    conn.execute(
        "UPDATE jobs SET status = 'failed', error = %s, finished_at = now() "
        "WHERE user_id = %s AND status = 'running' "
        "AND heartbeat_at < now() - make_interval(secs => %s)",
        (INTERRUPTED, user_id, STALE_SECONDS),
    )


def latest_job(conn: Conn, user_id: UUID) -> Optional[dict[str, Any]]:
    """The last sync or plan."""
    expire_stale(conn, user_id)
    return conn.execute(
        "SELECT id, kind, status, step, error, hint FROM jobs "
        "WHERE user_id = %s AND kind <> 'chat' ORDER BY started_at DESC LIMIT 1",
        (user_id,),
    ).fetchone()


def cancel(conn: Conn, user_id: UUID, *, chat: bool) -> None:
    conn.execute(
        "UPDATE jobs SET status = 'cancelled', finished_at = now() "
        "WHERE user_id = %s AND status = 'running' AND (kind = 'chat') = %s",
        (user_id, chat),
    )


class JobRunner:
    def __init__(self, pool: Pool, settings: HostedSettings, keys: KeyRing) -> None:
        self.pool = pool
        self.settings = settings
        self.keys = keys
        self._slots = threading.BoundedSemaphore(settings.max_workers)
        self._stopping = threading.Event()
        self._threads: set[threading.Thread] = set()

    # -- starting --------------------------------------------------------------

    def start(
        self, user: User, kind: Kind, *, question: str = "", chat_id: Optional[UUID] = None
    ) -> Job:
        if self._stopping.is_set() or not self._slots.acquire(blocking=False):
            raise Busy(message="The app is busy right now.", hint="Try again in a minute.")
        try:
            with self.pool.connection() as conn:
                job = self._prepare(conn, user, kind, question, chat_id)
            thread = threading.Thread(target=self._run, args=(job,), daemon=True)
            self._threads.add(thread)
            thread.start()
        except BaseException:
            self._slots.release()
            raise
        return job

    def _prepare(
        self, conn: Conn, user: User, kind: Kind, question: str, chat_id: Optional[UUID]
    ) -> Job:
        expire_stale(conn, user.id)
        try:
            row = conn.execute(
                "INSERT INTO jobs (user_id, kind) VALUES (%s, %s) RETURNING id", (user.id, kind)
            ).fetchone()
        except UniqueViolation as err:
            what = "Your last question" if kind == "chat" else "An update or plan"
            raise AccountError(message=f"{what} is still being worked on.") from err
        assert row is not None

        request: dict[str, Any] = {
            "kind": kind,
            "person": {
                "goal": user.goal,
                "lifestyle_notes": user.lifestyle_notes,
                "plan_days": user.plan_days,
            },
            "intervals_url": self.settings.intervals_url,
            "activities": training.load_activities(conn, user.id),
            "wellness": training.load_wellness(conn, user.id),
            "from_strava": 0,
        }
        state = conn.execute(
            "SELECT from_strava, coalesce(last_synced_at > now() - make_interval(mins => %s), "
            "false) AS fresh FROM intervals_connections WHERE user_id = %s",
            (FRESH_MINUTES, user.id),
        ).fetchone()
        if state:
            request["from_strava"] = state["from_strava"]
        if kind != "chat":
            credential = connection.load(conn, self.keys, user.id)
            if credential is None:
                raise AccountError(message="Connect Intervals.icu first.")
            request["sync_first"] = not (state and state["fresh"])
            if kind == "sync" or request["sync_first"]:
                request["credential"] = {"kind": credential.kind, "secret": credential.secret}
        else:
            history = training.load_messages(conn, user.id, chat_id) if chat_id else []
            if history is None:
                raise AccountError(message="This chat no longer exists.")
            latest = training.latest_plan(conn, user.id)
            request.update(
                question=question, history=history, plan=latest["plan"] if latest else None
            )

        held = None
        if kind != "sync":
            ai = self.settings.ai
            wanted = self.settings.plan_max_usd if kind == "plan" else self.settings.answer_max_usd
            held = spending.hold(conn, self.settings, user.id, kind, wanted)
            request["ai"] = {
                "api_key": ai.api_key,
                "base_url": ai.base_url,
                "model": ai.model,
                "chat_model": ai.chat_model,
                "limit_usd": str(held.usd),
                "input_usd_per_mtok": str(ai.input_usd_per_mtok),
                "output_usd_per_mtok": str(ai.output_usd_per_mtok),
                "zero_retention": ai.zero_retention,
            }
        return Job(row["id"], user, kind, request, held, question=question, chat_id=chat_id)

    # -- following -------------------------------------------------------------

    def _spawn(self, job: Job) -> subprocess.Popen[bytes]:
        env = {k: v for k in _PASSED_ON if (v := os.environ.get(k))}
        env["TZ"] = job.user.timezone  # "today" is the person's today
        return subprocess.Popen(
            [sys.executable, "-m", "trailtraining.hosted.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )

    @staticmethod
    def _feed(proc: subprocess.Popen[bytes], request: dict[str, Any]) -> None:
        assert proc.stdin is not None
        with contextlib.suppress(BrokenPipeError):  # it died; the reader notices
            proc.stdin.write(json.dumps(request, default=str).encode())
            proc.stdin.close()

    @staticmethod
    def _read(proc: subprocess.Popen[bytes], out: queue.SimpleQueue[Optional[Event]]) -> None:
        assert proc.stdout is not None
        with contextlib.suppress(ValueError):  # a line cut off when the process was stopped
            for line in proc.stdout:
                out.put(json.loads(line))
        out.put(None)

    def _run(self, job: Job) -> None:
        spent, at_risk = Decimal(0), Decimal(0)
        proc: Optional[subprocess.Popen[bytes]] = None
        try:
            proc = self._spawn(job)
            incoming: queue.SimpleQueue[Optional[Event]] = queue.SimpleQueue()
            threading.Thread(target=self._read, args=(proc, incoming), daemon=True).start()
            self._feed(proc, job.request)
            job.request = {}  # it holds a credential; don't keep it around

            deadline = time.monotonic() + TIME_LIMIT[job.kind]
            next_beat = 0.0
            step, ended = "", False
            while not ended:
                try:
                    event = incoming.get(timeout=TICK)
                except queue.Empty:
                    event = {"type": "tick"}
                if event is None:
                    raise RuntimeError(f"worker stopped early (exit code {proc.wait(10)})")
                kind = event["type"]
                if kind == "spend":
                    spent, at_risk = Decimal(event["spent"]), Decimal(event["at_risk"])
                elif kind == "step":
                    step = event["text"]
                elif kind in ("synced", "plan", "done"):
                    self._save(job, event)
                elif kind == "error":
                    log.warning("Job %s (%s) failed: %s", job.id, job.kind, event["log"])
                    self._fail(job, event["message"], event["hint"])
                    return
                elif kind == "end":
                    ended = True
                elif kind in ("lookup", "delta"):
                    job.events.put(event)
                if time.monotonic() >= next_beat:
                    next_beat = time.monotonic() + TICK
                    if not self._beat(job, step):
                        job.events.put({"type": "stopped"})
                        return
                if self._stopping.is_set():
                    self._fail(job, INTERRUPTED)
                    return
                if time.monotonic() > deadline:
                    self._fail(job, "This took too long, so it was stopped.", "Try again.")
                    return
            self._finish(job, "done")
        except _Cancelled:
            job.events.put({"type": "stopped"})
        except Exception as err:
            log.error("Job %s (%s) broke: %s", job.id, job.kind, for_the_log(err))
            with contextlib.suppress(Exception):
                self._fail(job, "Something went wrong on our side.", "Try again.")
        finally:
            try:
                if proc is not None:
                    proc.kill()
                    proc.wait()
                if job.held is not None:
                    # A call cut off half-way may still be billed, so count it in full.
                    with self.pool.connection() as conn:
                        spending.settle(conn, job.held, spent + at_risk)
            except Exception as err:
                log.error("Job %s keeps its full hold: %s", job.id, for_the_log(err))
            finally:
                job.events.put(None)
                self._slots.release()
                self._threads.discard(threading.current_thread())

    def _beat(self, job: Job, step: str) -> bool:
        with self.pool.connection() as conn:
            row = conn.execute(
                "UPDATE jobs SET heartbeat_at = now(), step = %s "
                "WHERE id = %s AND status = 'running' RETURNING 1",
                (step, job.id),
            ).fetchone()
        return row is not None

    def _save(self, job: Job, event: Event) -> None:
        with self.pool.connection() as conn:
            # Locking the job makes a deletion wait for this, or this find it cancelled.
            if not conn.execute(
                "SELECT 1 FROM jobs WHERE id = %s AND status = 'running' FOR UPDATE", (job.id,)
            ).fetchone():
                raise _Cancelled
            user_id = job.user.id
            if event["type"] == "synced":
                training.save_sync(
                    conn,
                    user_id,
                    activities=event["activities"],
                    wellness=event["wellness"],
                    from_strava=event["from_strava"],
                )
            elif event["type"] == "plan":
                training.save_plan(conn, user_id, event["plan"], event["evaluation"])
            else:
                chat_id = training.save_answer(
                    conn,
                    user_id,
                    job.chat_id,
                    question=job.question,
                    answer=event["text"],
                    lookups=event["lookups"],
                )
                event = {**event, "chat_id": str(chat_id)}
        if event["type"] == "done":
            job.events.put(event)

    def _finish(self, job: Job, status: str, error: str = "", hint: str = "") -> None:
        with self.pool.connection() as conn:
            conn.execute(
                "UPDATE jobs SET status = %s, error = %s, hint = %s, finished_at = now() "
                "WHERE id = %s AND status = 'running'",
                (status, error, hint, job.id),
            )

    def _fail(self, job: Job, message: str, hint: str = "") -> None:
        job.events.put({"type": "error", "message": message, "hint": hint})
        self._finish(job, "failed", message, hint)

    # -- stopping --------------------------------------------------------------

    def shutdown(self, timeout: float = 8.0) -> None:
        self._stopping.set()
        deadline = time.monotonic() + timeout
        for thread in list(self._threads):
            thread.join(max(0.0, deadline - time.monotonic()))


class _Cancelled(Exception):
    """The person stopped the job or deleted their data."""
