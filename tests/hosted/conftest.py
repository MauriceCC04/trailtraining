"""Hosted-app tests run against a real Postgres: set TEST_DATABASE_URL.

Locally they are skipped without it; in CI a missing database is an error, so they can't
silently stop running.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from trailtraining.hosted.app import Services, create_app
from trailtraining.hosted.db import open_pool
from trailtraining.hosted.security import new_encryption_key
from trailtraining.hosted.settings import HostedSettings

from tests.hosted.fake_services import Fakes, serve

ORIGIN = "http://localhost:8000"
PASSWORD = "correct horse battery"
SRC = str(Path(__file__).parents[2] / "src")


@pytest.fixture(scope="session")
def database_url() -> str:
    url = os.getenv("TEST_DATABASE_URL", "")
    if not url:
        if os.getenv("CI"):
            pytest.fail("TEST_DATABASE_URL must be set in CI")
        pytest.skip("set TEST_DATABASE_URL to run the hosted-app tests")
    return url


@pytest.fixture
def fakes() -> Iterator[Fakes]:
    state = Fakes(weeks=12)
    server = serve(state)
    yield state
    server.shutdown()
    server.server_close()


@pytest.fixture
def env(database_url: str, fakes: Fakes) -> dict[str, str]:
    return {
        "DATABASE_URL": database_url,
        "ENCRYPTION_KEYS": new_encryption_key("test"),
        "PUBLIC_URL": ORIGIN,
        "SIGNUP_CODE": "let-me-in",
        "OWNER_EMAIL": "owner@example.com",
        "OPERATOR_NAME": "Test <Operator>",
        "CONTACT_EMAIL": "help@example.com",
        "OPENROUTER_API_KEY": "sk-test-secret",
        "OPENROUTER_BASE_URL": f"{fakes.url}/ai",
        "INTERVALS_URL": fakes.url,
        "INTERVALS_CLIENT_ID": "42",
        "INTERVALS_CLIENT_SECRET": "client-secret",
    }


@pytest.fixture
def client(env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("PYTHONPATH", SRC)
    with open_pool(env["DATABASE_URL"], max_size=1) as pool, pool.connection() as conn:
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
    app = create_app(HostedSettings.from_env(env))
    with TestClient(app, base_url=ORIGIN, headers={"Origin": ORIGIN}) as c:
        yield c


@pytest.fixture
def services(client: TestClient) -> Services:
    found = client.app.state.services  # type: ignore[attr-defined]
    assert isinstance(found, Services)
    return found


@pytest.fixture
def sql(services: Services) -> Callable[..., list[dict[str, Any]]]:
    def run(query: str, *params: Any) -> list[dict[str, Any]]:
        with services.pool.connection() as conn:
            cursor = conn.execute(query, params)
            return cursor.fetchall() if cursor.description else []

    return run


@pytest.fixture
def set_limits(services: Services) -> Callable[..., None]:
    def change(**amounts: str) -> None:
        for name, amount in amounts.items():
            object.__setattr__(services.settings, name, Decimal(amount))

    return change
