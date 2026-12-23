"""Server settings, read once from the environment. See deploy/.env.example."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Optional
from urllib.parse import urlsplit

from trailtraining.llm.defaults import DEFAULT_GENERATION_MODEL
from trailtraining.util.errors import ConfigError


@dataclass(frozen=True)
class AiSettings:
    api_key: str = field(repr=False)
    model: str
    chat_model: str
    base_url: str
    # The most the model can cost per million tokens. Used to stop before a call, so
    # set these to the highest price OpenRouter lists for the model.
    input_usd_per_mtok: Decimal
    output_usd_per_mtok: Decimal
    zero_retention: bool


@dataclass(frozen=True)
class HostedSettings:
    database_url: str = field(repr=False)
    encryption_keys: str = field(repr=False)
    public_url: str
    signup_code: str = field(repr=False)
    owner_email: str
    operator_name: str
    contact_email: str
    intervals_url: str
    intervals_client_id: str
    intervals_client_secret: str = field(repr=False)
    ai: AiSettings
    person_monthly_usd: Decimal
    app_monthly_usd: Decimal
    plan_max_usd: Decimal
    answer_max_usd: Decimal
    max_workers: int
    db_pool_max: int
    proxy_hops: int

    @property
    def origin(self) -> str:
        parts = urlsplit(self.public_url)
        return f"{parts.scheme}://{parts.netloc}"

    @property
    def secure(self) -> bool:
        return self.public_url.startswith("https://")

    @property
    def oauth_ready(self) -> bool:
        return bool(self.intervals_client_id and self.intervals_client_secret)

    @property
    def oauth_redirect(self) -> str:
        return f"{self.origin}/connect/intervals/callback"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> HostedSettings:
        values = os.environ if env is None else env

        def text(name: str, default: str = "") -> str:
            return (values.get(name) or "").strip() or default

        def required(name: str) -> str:
            if value := text(name):
                return value
            raise ConfigError(message=f"{name} isn't set.", hint="See deploy/.env.example.")

        def money(name: str, default: str) -> Decimal:
            try:
                value = Decimal(text(name, default))
            except InvalidOperation as err:
                raise ConfigError(message=f"{name} must be an amount in dollars.") from err
            if not value.is_finite() or value < 0:
                raise ConfigError(message=f"{name} must be zero or more.")
            return value

        def whole(name: str, default: str, minimum: int) -> int:
            raw = text(name, default)
            if not raw.isdigit() or int(raw) < minimum:
                raise ConfigError(message=f"{name} must be a whole number, at least {minimum}.")
            return int(raw)

        public_url = required("PUBLIC_URL").rstrip("/")
        parts = urlsplit(public_url)
        local = parts.hostname in ("localhost", "127.0.0.1")
        if parts.scheme != "https" and not (parts.scheme == "http" and local):
            raise ConfigError(
                message="PUBLIC_URL must start with https:// (http only on localhost)."
            )
        model = text("TRAILTRAINING_LLM_MODEL", DEFAULT_GENERATION_MODEL)
        return cls(
            database_url=required("DATABASE_URL"),
            encryption_keys=required("ENCRYPTION_KEYS"),
            public_url=public_url,
            signup_code=text("SIGNUP_CODE"),
            owner_email=text("OWNER_EMAIL").lower(),
            operator_name=required("OPERATOR_NAME"),
            contact_email=required("CONTACT_EMAIL"),
            intervals_url=text("INTERVALS_URL", "https://intervals.icu").rstrip("/"),
            intervals_client_id=text("INTERVALS_CLIENT_ID"),
            intervals_client_secret=text("INTERVALS_CLIENT_SECRET"),
            ai=AiSettings(
                api_key=required("OPENROUTER_API_KEY"),
                model=model,
                chat_model=text("TRAILTRAINING_CHAT_MODEL", model),
                base_url=text("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
                input_usd_per_mtok=money("AI_INPUT_USD_PER_MTOK", "1.50"),
                output_usd_per_mtok=money("AI_OUTPUT_USD_PER_MTOK", "9.00"),
                zero_retention=text("AI_ZERO_RETENTION", "1").lower() not in ("0", "false", "no"),
            ),
            person_monthly_usd=money("PERSON_MONTHLY_USD", "3"),
            app_monthly_usd=money("APP_MONTHLY_USD", "25"),
            plan_max_usd=money("PLAN_MAX_USD", "0.75"),
            answer_max_usd=money("ANSWER_MAX_USD", "0.40"),
            max_workers=whole("MAX_WORKERS", "4", 1),
            db_pool_max=whole("DB_POOL_MAX", "8", 2),
            proxy_hops=whole("PROXY_HOPS", "0", 0),
        )
