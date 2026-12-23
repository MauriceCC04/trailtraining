from __future__ import annotations

import importlib.util

import pytest

# The hosted app is an optional extra: pip install -e ".[web]"
if not all(importlib.util.find_spec(m) for m in ("fastapi", "psycopg")):
    collect_ignore = ["hosted"]


@pytest.fixture(autouse=True)
def _isolated_trailtraining_home(monkeypatch, tmp_path_factory):
    """Keep every test away from the real ~/TrailTraining folder."""
    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path_factory.mktemp("tt-home")))
