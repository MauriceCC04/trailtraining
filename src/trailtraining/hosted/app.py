"""The web server: pages, sign-in, and a small JSON API for the page's script.

Rules every route follows: the person comes from the session cookie, never from the
request; anything that changes something needs our own Origin header; errors shown to a
person never contain someone's data.
"""

from __future__ import annotations

import html
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from datetime import datetime
from importlib import resources
from typing import Annotated, Any, Literal, Optional
from uuid import UUID
from zoneinfo import ZoneInfo, available_timezones

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, Field, field_validator

from trailtraining.chat.page import DRAWING_JS, PALETTE
from trailtraining.hosted import accounts, connection, jobs, spending, training
from trailtraining.hosted.accounts import AccountError, TooManyAttempts, User
from trailtraining.hosted.db import Pool, migrate, open_pool
from trailtraining.hosted.safe_log import for_the_log
from trailtraining.hosted.security import KeyRing
from trailtraining.hosted.settings import HostedSettings
from trailtraining.util.errors import TrailTrainingError

log = logging.getLogger(__name__)

MAX_BODY = 64_000
MAX_QUESTION = 8_000
_TIMEZONES = available_timezones()


class Services:
    def __init__(self, settings: HostedSettings) -> None:
        self.settings = settings
        self.keys = KeyRing(settings.encryption_keys)
        self.pool: Pool = open_pool(settings.database_url, max_size=settings.db_pool_max)
        migrate(self.pool)
        self.runner = jobs.JobRunner(self.pool, settings, self.keys)
        self.cookie = "__Host-session" if settings.secure else "session"

    def close(self) -> None:
        self.runner.shutdown()
        self.pool.close()


def _services(request: Request) -> Services:
    services = request.app.state.services
    assert isinstance(services, Services)
    return services


def _current_user(request: Request) -> User:
    services = _services(request)
    token = request.cookies.get(services.cookie)
    if token:
        with services.pool.connection() as conn:
            if user := accounts.session_user(conn, token):
                return user
    raise HTTPException(401, "Sign in first.")


Svc = Annotated[Services, Depends(_services)]
Me = Annotated[User, Depends(_current_user)]


# --- request bodies ---------------------------------------------------------------


def _timezone(value: str) -> str:
    return value if value in _TIMEZONES else "UTC"


class LoginBody(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=accounts.MAX_PASSWORD)


class SignupBody(LoginBody):
    code: str = Field(max_length=200)
    consent: Literal[True]
    timezone: str = "UTC"


class ResetBody(BaseModel):
    token: str = Field(max_length=200)
    password: str = Field(max_length=accounts.MAX_PASSWORD)


class ProfileBody(BaseModel):
    goal: str = Field(max_length=500)
    lifestyle_notes: str = Field(max_length=1000)
    plan_days: Literal[7, 14, 21, 28]
    timezone: str = "UTC"

    @field_validator("goal", "lifestyle_notes")
    @classmethod
    def _one_line(cls, value: str) -> str:
        return " ".join(value.replace("\x00", "").split())


class KeyBody(BaseModel):
    api_key: str = Field(min_length=8, max_length=200, pattern=r"^[A-Za-z0-9_\-]+$")


class QuestionBody(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    chat_id: Optional[UUID] = None

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.replace("\x00", "").strip()
        if not value:
            raise ValueError("empty question")
        return value


class PasswordBody(BaseModel):
    password: str = Field(max_length=accounts.MAX_PASSWORD)


# --- helpers ------------------------------------------------------------------------


def client_address(request: Request, proxy_hops: int) -> str:
    """The caller's address. Only the entries our own proxies added can be trusted."""
    forwarded = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",")]
    if proxy_hops and len(forwarded) >= proxy_hops:
        return forwarded[-proxy_hops]
    return request.client.host if request.client else "unknown"


def _sign_in(services: Services, response: Response, token: str) -> None:
    response.set_cookie(
        services.cookie,
        token,
        max_age=accounts.SESSION_DAYS * 86_400,
        httponly=True,
        secure=services.settings.secure,
        samesite="lax",
        path="/",
    )


def _sign_out(services: Services, response: Response) -> None:
    response.delete_cookie(
        services.cookie, path="/", secure=services.settings.secure, httponly=True, samesite="lax"
    )


def _count_attempt(services: Services, request: Request, email: str) -> None:
    address = client_address(request, services.settings.proxy_hops)
    with services.pool.connection() as conn:  # its own transaction, so failures count too
        accounts.count_attempt(conn, services.keys, email=email, address=address)


_GUARDRAIL_NOTES = {
    "Guardrails: set is_hard_day=false": "Some sessions were marked as easy instead of hard.",
    "Guardrails: adjusted hard-day streak": "Some hard days were made easier so they don't follow each other.",
    "Guardrails: converted ": "Rest was added where the plan had too little.",
    "Guardrails: enforced ramp rate": "The first week was limited so your training doesn't rise "
    "too fast.",
}


def _plain_notes(notes: list[Any]) -> list[str]:
    """Without the notes meant for someone reading the CLI's files."""
    out = []
    for note in map(str, notes):
        if ".json" in note:
            continue
        if note.startswith("Guardrails:"):
            note = next((v for k, v in _GUARDRAIL_NOTES.items() if note.startswith(k)), "")
        if note and note not in out:
            out.append(note)
    return out


def _plan_view(row: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The parts of a plan the page shows."""
    if row is None:
        return None
    plan, report = row["plan"], row["evaluation"]
    body = plan.get("plan") or {}
    return {
        "made": row["created_at"].isoformat(),
        "goal": re.sub(
            r" \(sports: [^)]*\)", "", str((plan.get("meta") or {}).get("primary_goal") or "")
        ),
        "readiness": re.sub(
            r"^Deterministic readiness: (\w+)(?: \(score ([\d.]+)\))?",
            lambda m: f"Your readiness: {m[1]}"
            + (f", {float(m[2]):.0f} out of 100" if m[2] else ""),
            str((plan.get("readiness") or {}).get("rationale") or ""),
        ),
        "totals": body.get("weekly_totals") or {},
        "days": body.get("days") or [],
        "recovery": (plan.get("recovery") or {}).get("actions") or [],
        "risks": [r.get("message") for r in plan.get("risks") or [] if isinstance(r, dict)],
        "notes": _plain_notes(plan.get("data_notes") or []),
        "broken_rules": [
            v.get("message") for v in report.get("violations") or [] if isinstance(v, dict)
        ],
    }


def _suggestions(has_activities: bool, has_sleep: bool, plan: bool, goal: bool) -> list[str]:
    out = []
    if has_activities:
        out.append("How do my last four weeks compare with the four before?")
        out.append("What were my hardest climbing days, and how did I recover?")
    if plan and has_activities:
        out.append("Is my plan harder than what I already do?")
    if goal:
        out.append("What should I work on most for my goal?")
    if has_sleep:
        out.append("How have my sleep and resting heart rate changed this month?")
    return out


def _source_names(sources: Optional[list[str]]) -> list[str]:
    names = {"GARMIN_CONNECT": "Garmin", "OAUTH_CLIENT": "a connected app", "UPLOAD": "file upload"}
    keep = {"COROS", "ZWIFT"}
    return sorted(
        {
            names.get(s.upper(), s if s.upper() in keep else s.replace("_", " ").title())
            for s in sources or []
        }
    )


def _static(name: str) -> str:
    return (resources.files("trailtraining.hosted") / "static" / name).read_text(encoding="utf-8")


# --- the app ------------------------------------------------------------------------


def create_app(settings: Optional[HostedSettings] = None) -> FastAPI:
    config = settings or HostedSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        services = app.state.services = Services(config)
        yield
        services.close()

    app = FastAPI(
        title="TrailTraining", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )

    _add_protection(app, config)
    _add_pages(app, config)
    _add_account_routes(app)
    _add_connection_routes(app)
    _add_training_routes(app)
    return app


def _add_protection(app: FastAPI, config: HostedSettings) -> None:
    security_headers = {
        "Content-Security-Policy": (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        ),
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Cache-Control": "no-store",
        **(
            {"Strict-Transport-Security": "max-age=31536000; includeSubDomains"}
            if config.secure
            else {}
        ),
    }

    @app.middleware("http")
    async def protect(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        async def answer() -> Response:
            try:
                return await call_next(request)
            except Exception as err:  # logged here, because the usual log would quote data
                log.error("%s %s broke: %s", request.method, request.url.path, for_the_log(err))
                return JSONResponse({"error": "Something went wrong on our side."}, 500)

        response: Response
        if request.method not in ("GET", "HEAD"):
            # Browsers always send Origin here, so another site can't act for a person.
            if request.headers.get("origin") != config.origin:
                response = JSONResponse({"error": "This request came from another site."}, 403)
            else:
                length = request.headers.get("content-length", "0")
                unknown = "transfer-encoding" in request.headers or not length.isdigit()
                if unknown or int(length) > MAX_BODY:
                    response = JSONResponse({"error": "That is too long."}, 413)
                else:
                    response = await answer()
        else:
            response = await answer()
        for name, value in security_headers.items():
            response.headers.setdefault(name, value)
        return response

    @app.exception_handler(TrailTrainingError)
    async def known_problem(_request: Request, err: TrailTrainingError) -> JSONResponse:
        if isinstance(err, TooManyAttempts):
            status = 429
        elif isinstance(err, jobs.Busy):
            status = 503
        elif isinstance(err, spending.SpendingCapReached):
            status = 402
        elif isinstance(err, AccountError):
            status = 400
        else:
            log.error("Unexpected %s: %s", type(err).__name__, err.message)
            return JSONResponse({"error": "Something went wrong on our side."}, 500)
        return JSONResponse({"error": err.message, "hint": err.hint or ""}, status)

    @app.exception_handler(HTTPException)
    async def refused(_request: Request, err: HTTPException) -> JSONResponse:
        return JSONResponse({"error": str(err.detail)}, err.status_code)

    @app.exception_handler(RequestValidationError)
    async def bad_request(_request: Request, _err: RequestValidationError) -> JSONResponse:
        # The default answer repeats the input, which can be a password.
        return JSONResponse({"error": "Something in the form isn't filled in correctly."}, 422)


def _add_pages(app: FastAPI, config: HostedSettings) -> None:
    index = _static("index.html")
    script = _static("app.js")
    shared = '"use strict";\n' + DRAWING_JS
    icon = _static("icon.svg")
    style = PALETTE + _static("app.css")
    privacy = (
        _static("privacy.html")
        .replace("{{operator}}", html.escape(config.operator_name))
        .replace("{{contact}}", html.escape(config.contact_email))
        .replace("{{session_days}}", str(accounts.SESSION_DAYS))
        .replace(
            "{{retention}}",
            "Requests only go to AI providers that say they don't keep them afterwards."
            if config.ai.zero_retention
            else "Requests only go to AI providers that say they don't train on them. A provider "
            "may keep them for a limited time, for example to check for abuse.",
        )
    )

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return index

    @app.get("/privacy", response_class=HTMLResponse)
    def privacy_page() -> str:
        return privacy

    @app.get("/static/{name}")
    def static(name: str) -> Response:
        files = {
            "app.js": (script, "text/javascript"),
            "drawing.js": (shared, "text/javascript"),
            "app.css": (style, "text/css"),
            "icon.svg": (icon, "image/svg+xml"),
        }
        if name not in files:
            raise HTTPException(404, "Not found.")
        text, kind = files[name]
        return Response(text, media_type=kind, headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    def health(services: Svc) -> JSONResponse:
        try:
            with services.pool.connection(timeout=3) as conn:
                conn.execute("SELECT 1")
        except (OperationalError, PoolTimeout):
            return JSONResponse({"ok": False}, 503)
        return JSONResponse({"ok": True})


def _add_account_routes(app: FastAPI) -> None:
    @app.post("/api/signup")
    def signup(body: SignupBody, request: Request, response: Response, services: Svc) -> Any:
        settings = services.settings
        email = accounts.clean_email(body.email)
        _count_attempt(services, request, email)
        if not settings.signup_code:
            raise AccountError(message="New accounts are closed at the moment.")
        if services.keys.fingerprint(body.code.strip()) != services.keys.fingerprint(
            settings.signup_code
        ):
            raise AccountError(message="That invitation code isn't right.")
        with services.pool.connection() as conn:
            user = accounts.create_user(
                conn,
                email,
                body.password,
                timezone=_timezone(body.timezone),
                is_owner=email == settings.owner_email,
            )
            token = accounts.start_session(conn, user.id)
        _sign_in(services, response, token)
        return {"ok": True}

    @app.post("/api/login")
    def login(body: LoginBody, request: Request, response: Response, services: Svc) -> Any:
        email = accounts.clean_email(body.email)
        _count_attempt(services, request, email)
        with services.pool.connection() as conn:
            user = accounts.check_login(conn, email, body.password)
            token = accounts.start_session(conn, user.id)
        _sign_in(services, response, token)
        return {"ok": True}

    @app.post("/api/logout")
    def logout(request: Request, response: Response, services: Svc) -> Any:
        if token := request.cookies.get(services.cookie):
            with services.pool.connection() as conn:
                accounts.end_session(conn, token)
        _sign_out(services, response)
        return {"ok": True}

    @app.post("/api/reset")
    def reset(body: ResetBody, services: Svc) -> Any:
        with services.pool.connection() as conn:
            accounts.reset_password(conn, body.token, body.password)
        return {"ok": True}

    @app.put("/api/profile")
    def profile(body: ProfileBody, me: Me, services: Svc) -> Any:
        with services.pool.connection() as conn:
            accounts.save_profile(
                conn,
                me.id,
                goal=body.goal,
                lifestyle_notes=body.lifestyle_notes,
                plan_days=body.plan_days,
                timezone=_timezone(body.timezone),
            )
        return {"ok": True}

    def confirm(me: User, body: PasswordBody, request: Request, services: Services) -> None:
        _count_attempt(services, request, me.email)
        with services.pool.connection() as conn:
            accounts.confirm_password(conn, me.id, body.password)

    @app.post("/api/delete-data")
    def delete_data(body: PasswordBody, request: Request, me: Me, services: Svc) -> Any:
        confirm(me, body, request, services)
        with services.pool.connection() as conn:
            credential = connection.load(conn, services.keys, me.id)
            accounts.delete_training_data(conn, me.id)
        connection.revoke(services.settings, credential)
        return {"ok": True}

    @app.post("/api/delete-account")
    def delete_account(
        body: PasswordBody, request: Request, response: Response, me: Me, services: Svc
    ) -> Any:
        confirm(me, body, request, services)
        with services.pool.connection() as conn:
            credential = connection.load(conn, services.keys, me.id)
            accounts.delete_account(conn, me.id)
        connection.revoke(services.settings, credential)
        _sign_out(services, response)
        return {"ok": True}


def _add_connection_routes(app: FastAPI) -> None:
    @app.post("/api/connect/oauth")
    def connect(me: Me, services: Svc) -> Any:
        with services.pool.connection() as conn:
            return {"url": connection.start_oauth(conn, services.settings, me.id)}

    @app.get("/connect/intervals/callback")
    def callback(
        me: Me, services: Svc, state: str = "", code: str = "", error: str = ""
    ) -> RedirectResponse:
        try:
            with services.pool.connection() as conn:
                verifier = connection.take_verifier(conn, me.id, state)
            if error or not code:
                return RedirectResponse("/#connect-refused", 303)
            credential = connection.exchange_code(services.settings, code, verifier)
        except AccountError as err:
            log.info("Connecting failed: %s", err.message)
            return RedirectResponse("/#connect-failed", 303)
        with services.pool.connection() as conn:
            jobs.cancel(conn, me.id, chat=False)  # it may be fetching the previous athlete
            connection.save(conn, services.keys, me.id, credential)
        return RedirectResponse("/#connected", 303)

    @app.post("/api/connect/key")
    def connect_key(body: KeyBody, me: Me, services: Svc) -> Any:
        if not me.is_owner:  # see connection.py: the API terms don't allow it for others
            raise HTTPException(403, "Connect through Intervals.icu instead.")
        credential = connection.check_key(services.settings, body.api_key)
        with services.pool.connection() as conn:
            jobs.cancel(conn, me.id, chat=False)  # it may be fetching the previous athlete
            connection.save(conn, services.keys, me.id, credential)
        return {"ok": True}

    @app.post("/api/disconnect")
    def disconnect(me: Me, services: Svc) -> Any:
        with services.pool.connection() as conn:
            credential = connection.load(conn, services.keys, me.id)
            jobs.cancel(conn, me.id, chat=False)
            conn.execute("DELETE FROM intervals_connections WHERE user_id = %s", (me.id,))
        connection.revoke(services.settings, credential)
        return {"ok": True}


def _add_training_routes(app: FastAPI) -> None:
    @app.get("/api/me")
    def state(me: Me, services: Svc) -> Any:
        settings = services.settings
        today = datetime.now(ZoneInfo(me.timezone)).date()
        with services.pool.connection() as conn:
            link = conn.execute(
                "SELECT kind, athlete_name, last_synced_at, from_strava "
                "FROM intervals_connections WHERE user_id = %s",
                (me.id,),
            ).fetchone()
            numbers = training.overview(conn, me.id)
            plan = _plan_view(training.latest_plan(conn, me.id))
            return {
                "email": me.email,
                "today": today.isoformat(),
                "goal": me.goal,
                "lifestyle_notes": me.lifestyle_notes,
                "plan_days": me.plan_days,
                "connection": link,
                "can_use_oauth": settings.oauth_ready,
                "can_use_key": me.is_owner,
                "activities": numbers["activities"],
                "last_activity": numbers["last_activity"],
                "sources": _source_names(numbers["sources"]),
                "weeks": training.weekly_hours(conn, me.id, today),
                "plan": plan,
                "job": jobs.latest_job(conn, me.id),
                "chats": training.list_chats(conn, me.id),
                "suggestions": _suggestions(
                    bool(numbers["activities"]), bool(numbers["nights"]), bool(plan), bool(me.goal)
                ),
                "spent": float(spending.spent_this_month(conn, me.id)),
                "limit": float(settings.person_monthly_usd),
                "model": settings.ai.chat_model,
            }

    @app.post("/api/sync")
    def sync(me: Me, services: Svc) -> Any:
        return {"job": services.runner.start(me, "sync").id}

    @app.post("/api/plan")
    def make_plan(me: Me, services: Svc) -> Any:
        return {"job": services.runner.start(me, "plan").id}

    @app.get("/api/job")
    def job(me: Me, services: Svc) -> Any:
        with services.pool.connection() as conn:
            return jobs.latest_job(conn, me.id)

    @app.post("/api/stop")
    def stop(me: Me, services: Svc, chat: bool = False) -> Any:
        with services.pool.connection() as conn:
            jobs.cancel(conn, me.id, chat=chat)
        return {"ok": True}

    @app.get("/api/chats/{chat_id}")
    def chat(chat_id: UUID, me: Me, services: Svc) -> Any:
        with services.pool.connection() as conn:
            messages = training.load_messages(conn, me.id, chat_id)
        if messages is None:
            raise HTTPException(404, "This chat no longer exists.")
        return {"messages": messages}

    @app.delete("/api/chats/{chat_id}")
    def remove_chat(chat_id: UUID, me: Me, services: Svc) -> Any:
        with services.pool.connection() as conn:
            training.delete_chat(conn, me.id, chat_id)
        return {"ok": True}

    @app.post("/api/ask")
    def ask(body: QuestionBody, me: Me, services: Svc) -> StreamingResponse:
        """One JSON object per line, as things happen. An empty line keeps the line open."""
        running = services.runner.start(me, "chat", question=body.question, chat_id=body.chat_id)

        def lines() -> Iterator[str]:
            for event in running.follow():
                yield (json.dumps(event, ensure_ascii=False) if event else "") + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")
