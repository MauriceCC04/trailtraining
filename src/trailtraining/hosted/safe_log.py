"""Describing errors for the server log without anyone's data in them."""

from __future__ import annotations

import traceback
from pathlib import Path


def for_the_log(err: Exception) -> str:
    """Where it broke, without the message: messages can quote someone's data
    (Postgres repeats the whole row that it refused)."""
    causes: list[str] = []
    cause = err.__cause__
    status = getattr(err, "status_code", None) or getattr(cause, "status_code", None)
    while cause is not None and len(causes) < 3:
        causes.append(type(cause).__name__)
        cause = cause.__cause__
    frames = traceback.extract_tb(err.__traceback__)[-4:]
    where = " > ".join(f"{Path(f.filename).name}:{f.lineno}" for f in frames)
    chain = " from ".join([type(err).__name__, *causes])
    return f"{chain}{f' (HTTP {status})' if status else ''} at {where}"
