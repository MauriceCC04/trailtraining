from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_trailtraining_home(monkeypatch, tmp_path_factory):
    """Keep every test away from the real ~/TrailTraining folder."""
    monkeypatch.setenv("TRAILTRAINING_HOME", str(tmp_path_factory.mktemp("tt-home")))
