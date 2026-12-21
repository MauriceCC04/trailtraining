from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Callable

from trailtraining.util.errors import TrailTrainingError

log = logging.getLogger(__name__)


def _run(func: Callable[[], None]) -> None:
    try:
        func()
    except SystemExit:
        raise
    except TrailTrainingError as err:
        log.error("%s", err.message)
        print(f"Error: {err.message}", file=sys.stderr)
        if err.hint:
            print(f"Hint: {err.hint}", file=sys.stderr)
        raise SystemExit(err.exit_code) from err
    except Exception as err:
        log.exception("Unhandled error")
        raise SystemExit(1) from err


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_env_value(raw_value: str) -> str:
    """Parse the value part of a ``KEY=value`` line.

    Supports the common dotenv conventions:

    - ``KEY="quoted value"   # comment`` -> ``quoted value``
    - ``KEY='quoted value'`` -> ``quoted value``
    - ``KEY=bare value # comment`` -> ``bare value``
    - ``KEY=abc#def`` -> ``abc#def`` (``#`` only starts a comment after whitespace)
    """
    value = raw_value.strip()
    if value[:1] in {'"', "'"}:
        quote = value[0]
        end = value.find(quote, 1)
        while quote == '"' and end > 0 and value[end - 1] == "\\":
            end = value.find(quote, end + 1)
        if end > 0:
            inner = value[1:end]
            return inner.replace('\\"', '"') if quote == '"' else inner
        # Unterminated quote: keep the old lenient behaviour.
        return value.strip(quote)

    for idx, ch in enumerate(value):
        if ch == "#" and idx > 0 and value[idx - 1] in (" ", "\t"):
            return value[:idx].rstrip()
    return value


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        k, v = line.split("=", 1)
        k = k.strip()
        if k and k not in os.environ:
            os.environ[k] = _parse_env_value(v)


def apply_profile(profile: str) -> str:
    profile = (profile or "default").strip() or "default"
    os.environ["TRAILTRAINING_PROFILE"] = profile

    env_path = Path.home() / ".trailtraining" / "profiles" / f"{profile}.env"
    _load_env_file(env_path)

    os.environ.setdefault(
        "TRAILTRAINING_BASE_DIR",
        str(Path.home() / "trailtraining-data" / profile),
    )

    return profile
