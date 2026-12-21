from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, MutableMapping
from pathlib import Path

from trailtraining.util.errors import TrailTrainingError

log = logging.getLogger(__name__)


def _run(func: Callable[[], None]) -> None:
    """Run a command, turning exceptions into short messages and exit codes.

    Full tracebacks are only shown with --log-level DEBUG.
    """
    try:
        func()
    except SystemExit:
        _print_usage_summary()
        raise
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        raise SystemExit(130) from None
    except TrailTrainingError as err:
        log.debug("Command failed", exc_info=True)
        print(f"Error: {err.message}", file=sys.stderr)
        if err.hint:
            print(f"Hint: {err.hint}", file=sys.stderr)
        raise SystemExit(err.exit_code) from err
    except Exception as err:
        log.debug("Unhandled error", exc_info=True)
        detail = str(err).strip()
        print(
            f"Error: unexpected {type(err).__name__}" + (f": {detail}" if detail else ""),
            file=sys.stderr,
        )
        print(
            "Hint: rerun with --log-level DEBUG to see the full traceback. "
            "If it looks like a bug, please report it.",
            file=sys.stderr,
        )
        raise SystemExit(1) from err
    else:
        _print_usage_summary()


def _print_usage_summary() -> None:
    from trailtraining.llm.usage import session_summary_line

    line = session_summary_line()
    if line:
        print(line, file=sys.stderr)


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


# Settings this process read from files (not from the user's shell).
_LOADED: dict[str, str] = {}


def _forget_loaded_settings(env: MutableMapping[str, str]) -> None:
    for key, value in _LOADED.items():
        if env.get(key) == value:
            env.pop(key, None)


def environment_for_other_profile() -> dict[str, str]:
    """The user's shell environment without the current profile's settings.

    Child processes must not inherit them: environment values win over a profile's
    settings file, so one person's keys and data folder would be used for everyone.
    """
    env = dict(os.environ)
    _forget_loaded_settings(env)
    for key in ("TRAILTRAINING_PROFILE", "TRAILTRAINING_BASE_DIR"):
        env.pop(key, None)
    return env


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
            os.environ[k] = _LOADED[k] = _parse_env_value(v)


def apply_profile(profile: str) -> str:
    """Load a profile's settings into the environment.

    Precedence: shell environment > the profile's settings > shared settings
    (~/TrailTraining/settings.env). Old-style profiles (~/.trailtraining/profiles)
    keep working until `trailtraining migrate`.
    """
    from trailtraining import home

    profile = (profile or "default").strip() or "default"
    os.environ["TRAILTRAINING_PROFILE"] = profile

    # Loading a second profile must not keep the first one's settings.
    _forget_loaded_settings(os.environ)
    _LOADED.clear()
    _load_env_file(home.settings_file(profile))
    _load_env_file(home.shared_settings_file())

    if not os.environ.get("TRAILTRAINING_BASE_DIR"):
        base = str(home.default_data_dir(profile))
        os.environ["TRAILTRAINING_BASE_DIR"] = _LOADED["TRAILTRAINING_BASE_DIR"] = base
    return profile
