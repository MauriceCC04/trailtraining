"""One sync, plan or answer, for one person, in a process of its own.

`python -m trailtraining.hosted.worker` reads a JSON request from stdin and writes one JSON
event per line to stdout. The CLI's code keeps settings in the environment and data in
files; a fresh process and folder per request means two people's data can never mix. The
process gets no database address and no encryption key.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from trailtraining.hosted.safe_log import for_the_log
from trailtraining.util.errors import MissingArtifactError, TrailTrainingError

Emit = Callable[[dict[str, Any]], None]

NO_DATA = "There is no training data to work with yet."
NO_DATA_HINT = (
    "Connect your watch to Intervals.icu (Settings > Connections there), then update your data."
)
CLI_STALE_HINT = "Run `run-all-intervals` (or `run-all`) first for an up-to-date plan."
HOSTED_STALE_HINT = "Check that your watch still sends its data to Intervals.icu."


def _set_environment(request: dict[str, Any], folder: Path) -> None:
    person, ai = request["person"], request.get("ai") or {}
    credential = request.get("credential") or {}
    token_name = (
        "INTERVALS_ACCESS_TOKEN" if credential.get("kind") == "oauth" else "INTERVALS_API_KEY"
    )
    os.environ.update(
        {
            "TRAILTRAINING_HOME": str(folder / "home"),
            "TRAILTRAINING_BASE_DIR": str(folder / "data"),
            "TRAILTRAINING_ACTIVITY_SOURCE": "intervals",
            "TRAILTRAINING_WELLNESS_PROVIDER": "intervals",
            "TRAILTRAINING_WELLNESS_LOOKBACK_DAYS": "365",
            "TRAILTRAINING_PRIMARY_GOAL": person["goal"],
            "TRAILTRAINING_LIFESTYLE_NOTES": person["lifestyle_notes"],
            "TRAILTRAINING_PLAN_DAYS": str(person["plan_days"]),
            "TRAILTRAINING_LLM_MODEL": ai.get("model", ""),
            "TRAILTRAINING_CHAT_MODEL": ai.get("chat_model", ""),
            "INTERVALS_BASE_URL": f"{request['intervals_url']}/api/v1",
            "INTERVALS_ATHLETE_ID": "0",  # the person the credential belongs to
            token_name: credential.get("secret", ""),
        }
    )


def _use_budgeted_ai(ai: dict[str, Any], emit: Emit) -> Any:
    from openai import OpenAI

    from trailtraining.hosted.budget import BudgetedClient
    from trailtraining.llm.shared import use_client_factory

    client = BudgetedClient(
        OpenAI(
            base_url=ai["base_url"],
            api_key=ai["api_key"],
            timeout=300,
            max_retries=0,  # a repeated call could be billed twice
            default_headers={"X-OpenRouter-Title": "trailtraining"},
        ),
        limit_usd=Decimal(ai["limit_usd"]),
        input_usd_per_mtok=Decimal(ai["input_usd_per_mtok"]),
        output_usd_per_mtok=Decimal(ai["output_usd_per_mtok"]),
        zero_retention=ai["zero_retention"],
        report=lambda spent, at_risk: emit(
            {"type": "spend", "spent": str(spent), "at_risk": str(at_risk)}
        ),
    )
    use_client_factory(lambda: client)
    return client


def _write_data(request: dict[str, Any]) -> tuple[Path, Path]:
    from trailtraining import config
    from trailtraining.activity_source import INTERVALS_FILE
    from trailtraining.util.state import save_json

    config.ensure_directories()
    paths = config.current().paths
    save_json(
        paths.processing_directory / INTERVALS_FILE,
        {"activities": request["activities"], "from_strava": request["from_strava"]},
    )
    save_json(paths.processing_directory / "filtered_sleep.json", request["wellness"])
    if request.get("plan"):
        save_json(paths.prompting_directory / "coach_brief_training-plan.json", request["plan"])
    return paths.processing_directory, paths.prompting_directory


def _sync(request: dict[str, Any], emit: Emit) -> None:
    from trailtraining.activity_source import load_intervals
    from trailtraining.pipelines import intervals
    from trailtraining.util.state import load_json

    emit({"type": "step", "text": "Getting your data from Intervals.icu"})
    processing, _ = _write_data(request)
    intervals.main()
    activities, from_strava = load_intervals(processing)
    request.update(
        activities=activities,
        wellness=load_json(processing / "filtered_sleep.json", default=[]),
        from_strava=from_strava,
    )
    emit({"type": "synced", **{k: request[k] for k in ("activities", "wellness", "from_strava")}})


def _plan(request: dict[str, Any], emit: Emit) -> None:
    if request["sync_first"]:
        _sync(request, emit)
    if not request["activities"] and not request["wellness"]:
        raise MissingArtifactError(message=NO_DATA, hint=NO_DATA_HINT)
    _use_budgeted_ai(request["ai"], emit)

    from trailtraining.data import combine
    from trailtraining.llm.coach import CoachConfig, run_coach_brief
    from trailtraining.llm.constraints import constraint_config_from_env
    from trailtraining.llm.eval import evaluate_training_plan_quality_file

    emit({"type": "step", "text": "Working out your load and readiness"})
    request.pop("plan", None)
    _write_data(request)
    combine.main()
    emit({"type": "step", "text": "Writing your plan. This can take a few minutes"})
    text, path = run_coach_brief(prompt="training-plan", cfg=CoachConfig.from_env())
    assert path is not None
    emit({"type": "step", "text": "Checking the plan against the training rules"})
    report, _ = evaluate_training_plan_quality_file(path, cfg=constraint_config_from_env())
    plan = json.loads(text)
    plan["data_notes"] = [
        str(n).replace(CLI_STALE_HINT, HOSTED_STALE_HINT) for n in plan.get("data_notes") or []
    ]
    emit({"type": "plan", "plan": plan, "evaluation": report})


def _chat(request: dict[str, Any], emit: Emit) -> None:
    client = _use_budgeted_ai(request["ai"], emit)

    from trailtraining.chat.data import load_view
    from trailtraining.chat.engine import ask

    folders = _write_data(request)
    view = load_view(*folders, today=date.today(), hosted=True)
    for event in ask(client, view, request["history"], request["question"]):
        emit({k: v for k, v in event.items() if k != "cost_usd"})


KINDS: dict[str, Callable[[dict[str, Any], Emit], None]] = {
    "sync": _sync,
    "plan": _plan,
    "chat": _chat,
}


def explain(err: Exception) -> tuple[str, str]:
    """What the person sees. The CLI's hints name commands and settings they don't have."""
    from trailtraining.hosted.budget import OverBudget

    if isinstance(err, OverBudget):
        return err.message, err.hint or ""
    if isinstance(err, MissingArtifactError):
        return NO_DATA, NO_DATA_HINT
    if isinstance(err, TrailTrainingError):
        if "Intervals" in err.message:
            if "refused access" in err.message:
                return (
                    "Intervals.icu no longer accepts this connection.",
                    "Disconnect it in Settings and connect again.",
                )
            return "Intervals.icu didn't answer as expected.", "Try again in a few minutes."
        if "OpenRouter" not in err.message and "AI" in err.message:
            return err.message, "Try again."
    if getattr(err, "status_code", None) or "OpenRouter" in str(err):
        return "The AI service isn't available right now.", "Try again in a few minutes."
    return "Something went wrong on our side.", "Try again. Nothing was changed."


def main() -> None:
    # Keep stdout for events only: the CLI prints progress, which would mix in.
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
    quiet = os.open(os.devnull, os.O_WRONLY)
    os.dup2(quiet, 1)

    def emit(event: dict[str, Any]) -> None:
        channel.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        channel.flush()

    request = json.loads(sys.stdin.buffer.read())
    os.dup2(quiet, 2)  # from here on, messages could contain someone's data
    with tempfile.TemporaryDirectory(prefix="tt-") as folder:
        _set_environment(request, Path(folder))
        try:
            KINDS[request["kind"]](request, emit)
        except Exception as err:
            message, hint = explain(err)
            emit({"type": "error", "message": message, "hint": hint, "log": for_the_log(err)})
        else:
            emit({"type": "end"})


if __name__ == "__main__":
    main()
