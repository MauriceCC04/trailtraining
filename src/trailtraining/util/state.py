# src/trailtraining/util/state.py

from __future__ import annotations

import datetime
import json
import os
import tempfile
from pathlib import Path
from typing import Any, TypeVar, Union

from pydantic import BaseModel, ValidationError

from trailtraining.util.errors import ArtifactError, MissingArtifactError

PathLike = Union[str, Path]
ModelT = TypeVar("ModelT", bound=BaseModel)


def load_json(path: PathLike, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ArtifactError(
            message=f"Invalid JSON in {p}",
            hint=f"Parse error at line {err.lineno}, column {err.colno}: {err.msg}",
        ) from err
    except OSError as err:
        raise ArtifactError(
            message=f"Could not read {p}",
            hint=str(err),
        ) from err


def load_model_artifact(
    path: PathLike,
    model: type[ModelT],
    *,
    what: str,
    hint: str,
) -> ModelT:
    """Load a JSON artifact and validate it, with errors a user can act on.

    Missing files raise MissingArtifactError (with ``hint`` saying which command
    produces it); files that don't match the contract raise ArtifactError naming
    the first problem instead of a long pydantic dump.
    """
    p = Path(path).expanduser()
    raw = load_json(p, default=None)
    if raw is None:
        raise MissingArtifactError(message=f"No {what} found at {p}", hint=hint)
    try:
        return model.model_validate(raw)
    except ValidationError as err:
        first = err.errors()[0]
        loc = ".".join(str(part) for part in first.get("loc", ())) or "(root)"
        count = err.error_count()
        raise ArtifactError(
            message=(
                f"{p.name} is not a valid {what}: {loc}: {first.get('msg')}"
                + (f" (+{count - 1} more problem(s))" if count > 1 else "")
            ),
            hint="Regenerate the file, or check that the path points at the right file.",
        ) from err


PLAN_HINT = "Run `trailtraining coach --prompt training-plan` first, or pass --input <plan.json>."
EVAL_REPORT_HINT = (
    "Run `trailtraining eval-coach` first (add --soft-eval for AI feedback), "
    "or pass --report <eval_report.json>."
)


def atomic_write_text(path: PathLike, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def _json_default(o: object) -> str:
    if isinstance(o, (datetime.date, datetime.datetime)):
        return o.isoformat()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def save_json(
    path: PathLike,
    obj: Any,
    *,
    compact: bool = True,
    ensure_ascii: bool = False,
) -> None:
    if compact:
        text = json.dumps(
            obj, ensure_ascii=ensure_ascii, separators=(",", ":"), default=_json_default
        )
    else:
        text = json.dumps(
            obj, ensure_ascii=ensure_ascii, indent=2, sort_keys=True, default=_json_default
        )
    atomic_write_text(path, text)
