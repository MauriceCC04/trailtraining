# src/trailtraining/commands/parser.py
from __future__ import annotations

import argparse
import os

from trailtraining.commands.chat_commands import cmd_chat
from trailtraining.commands.goal_commands import cmd_goal
from trailtraining.commands.insight_commands import cmd_fuel, cmd_status, cmd_today
from trailtraining.commands.llm_commands import (
    cmd_coach,
    cmd_eval_coach,
    cmd_revise_plan,
    cmd_run_training_cycle,
)
from trailtraining.commands.pipeline_commands import (
    cmd_auth_strava,
    cmd_combine,
    cmd_connect,
    cmd_doctor,
    cmd_fetch_garmin,
    cmd_fetch_intervals,
    cmd_fetch_strava,
    cmd_forecast,
    cmd_init,
    cmd_plan_to_ics,
    cmd_run_all,
    cmd_run_all_intervals,
)
from trailtraining.commands.tools_commands import (
    cmd_completion,
    cmd_config,
    cmd_migrate,
    cmd_open,
    cmd_profiles,
    cmd_report,
    cmd_schedule,
    cmd_usage,
    cmd_use,
)


def _style_choices() -> list[str]:
    from trailtraining.sports import PROFILES, STYLE_ALIASES

    return sorted(set(PROFILES) | {"trailrunning", "triathlon"} | set(STYLE_ALIASES))


_STYLE_CHOICES = _style_choices()


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _hour_of_day(value: str) -> int:
    try:
        hour = int(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"expected an hour 0-23, got {value!r}") from err
    if not 0 <= hour <= 23:
        raise argparse.ArgumentTypeError(f"expected an hour 0-23, got {hour}")
    return hour


def _add_llm_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["none", "low", "medium", "high", "xhigh"],
    )
    parser.add_argument("--verbosity", default=None, choices=["low", "medium", "high"])
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Only used if --reasoning-effort none (API restriction).",
    )


def _add_goal_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--goal",
        default=None,
        help="Primary athlete goal used by generation and soft evaluation.",
    )


def _plan_start_value(value: str) -> str:
    from trailtraining.llm.plan_dates import parse_plan_start
    from trailtraining.util.errors import ConfigError

    try:
        parse_plan_start(value)
    except ConfigError as err:
        raise argparse.ArgumentTypeError(f"{err.message} ({err.hint})") from err
    return value


def _add_plan_start_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plan-start",
        type=_plan_start_value,
        default=None,
        dest="plan_start",
        metavar="DATE",
        help=(
            "First day of the plan: YYYY-MM-DD, 'today' or 'tomorrow' "
            "(default: tomorrow, or TRAILTRAINING_PLAN_START)."
        ),
    )


def _add_lifestyle_notes_arg(parser: argparse.ArgumentParser) -> None:
    """Add --lifestyle-notes to a subparser."""
    parser.add_argument(
        "--lifestyle-notes",
        default=None,
        dest="lifestyle_notes",
        help=(
            "Schedule or lifestyle constraints that affect session placement "
            "(e.g. 'Weekdays: road runs or cycling only. One long mountain day "
            "on Saturday or Sunday.'). Overrides TRAILTRAINING_LIFESTYLE_NOTES env var. "
            "Stored in meta.lifestyle_notes and used by the soft evaluator to avoid "
            "penalizing schedule-constrained choices."
        ),
    )


def _add_clean_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Start fresh: clear downloads AND saved plans (one backup is kept in .data/backup). "
        "Strava then only goes back one year.",
    )
    parser.add_argument(
        "--clean-processing",
        action="store_true",
        help="Clear downloads before running (one backup is kept in .data/backup).",
    )
    parser.add_argument(
        "--clean-prompting",
        action="store_true",
        help="Clear saved plans and results first (one backup is kept in .data/backup).",
    )


def _add_input_output_args(
    parser: argparse.ArgumentParser,
    *,
    input_help: str = "Input path",
    output_help: str = "Output path",
    add_input: bool = True,
    add_output: bool = True,
) -> None:
    if add_input:
        parser.add_argument("--input", default=None, help=input_help)
    if add_output:
        parser.add_argument("--output", default=None, help=output_help)


def _add_soft_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--soft-eval", action="store_true", help="Run rubric-based soft evaluation")
    parser.add_argument(
        "--soft-eval-model", default=None, help="OpenRouter model for soft evaluation"
    )
    parser.add_argument(
        "--soft-eval-runs",
        type=int,
        default=1,
        dest="soft_eval_runs",
        metavar="N",
        help=(
            "Run the soft evaluator N times, aggregate the runs into a consensus assessment, "
            "and report per-marker score variance."
        ),
    )
    parser.add_argument(
        "--soft-eval-reasoning-effort",
        default=None,
        choices=["none", "low", "medium", "high", "xhigh"],
    )
    parser.add_argument("--soft-eval-verbosity", default=None, choices=["low", "medium", "high"])
    parser.add_argument(
        "--skip-synthesis",
        action="store_true",
        dest="skip_synthesis",
        help="Skip the synthesis LLM call during soft evaluation.",
    )
    parser.add_argument(
        "--no-parallel-batches",
        action="store_true",
        dest="no_parallel_batches",
        help="Run soft-eval rubric batches sequentially instead of in parallel.",
    )


def build_parser() -> argparse.ArgumentParser:
    from trailtraining import __version__

    parser = argparse.ArgumentParser(
        prog="trailtraining",
        description=(
            "TrailTraining: turn your Strava + Intervals.icu/Garmin data into readiness "
            "forecasts and auditable training plans."
        ),
        epilog=(
            "New here? Run `trailtraining --profile <name> init`, then `doctor`.\n"
            "Every day: `trailtraining today` (fetch + readiness + today's session + fuel).\n"
            "Deeper: status, report, fuel. Planning: coach -> eval-coach -> revise-plan -> plan-to-ics."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    from trailtraining.home import default_profile

    parser.add_argument(
        "--profile",
        default=default_profile(),
        help=(
            "Whose data to use (a folder in ~/TrailTraining). Default: the profile chosen "
            "with `trailtraining use`, or the only one."
        ),
    )
    parser.add_argument(
        "--log-level",
        default=((os.getenv("TRAILTRAINING_LOG_LEVEL") or "INFO").upper()),
        choices=["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"],
        help="Logging verbosity (or set TRAILTRAINING_LOG_LEVEL).",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser(
        "init", help="Set up a person: creates ~/TrailTraining/<profile>/settings.env"
    )
    init_p.add_argument("--force", action="store_true", help="Overwrite an existing profile.")
    init_p.add_argument(
        "--template",
        action="store_true",
        help="Write a commented template to fill in by hand instead of asking questions.",
    )
    init_p.set_defaults(func=cmd_init)

    sub.add_parser(
        "doctor", help="Check your setup and data, and suggest the next command"
    ).set_defaults(func=cmd_doctor)

    chat_p = sub.add_parser(
        "chat", help="Ask questions about your training in a chat window (uses AI)"
    )
    chat_p.add_argument("question", nargs="*", help="Ask one question here and print the answer.")
    chat_p.add_argument(
        "--terminal", action="store_true", help="Chat in the terminal instead of a window."
    )
    chat_p.add_argument(
        "--no-browser", action="store_true", help="Print the link instead of opening it."
    )
    chat_p.set_defaults(func=cmd_chat)

    today_p = sub.add_parser(
        "today", help="Daily brief: update data, readiness, today's session, fueling"
    )
    today_p.add_argument("--no-fetch", action="store_true", help="Use saved data; don't download.")
    today_p.add_argument(
        "--quiet", action="store_true", help="Only save Reports/today.txt (for scheduled runs)."
    )
    today_p.add_argument("--notify", action="store_true", help="Show a desktop notification.")
    today_p.add_argument("--verbose", action="store_true", help="Show the download output.")
    today_p.add_argument("--all", action="store_true", help="Run for every profile.")
    today_p.set_defaults(func=cmd_today)

    status_p = sub.add_parser(
        "status", help="Training status: trends, intensity mix, plan adherence, race checks, flags"
    )
    status_p.add_argument("--weeks", type=int, default=8, help="Weeks to show (default 8).")
    status_p.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    status_p.add_argument(
        "--explain", action="store_true", help="Also ask the AI coach to interpret it."
    )
    status_p.add_argument("--model", default=None, help="Model for --explain.")
    status_p.add_argument("--all", action="store_true", help="Run for every profile.")
    status_p.set_defaults(func=cmd_status)

    fuel_p = sub.add_parser("fuel", help="Fueling targets for your upcoming plan days")
    fuel_p.add_argument("--days", type=int, default=7, help="Days to show (default 7).")
    fuel_p.add_argument("--json", action="store_true", help="Print targets as JSON.")
    fuel_p.set_defaults(func=cmd_fuel)

    report_p = sub.add_parser("report", help="Build an HTML report with charts and open it")
    report_p.add_argument("--output", default=None, help="Where to save (default: report.html).")
    report_p.add_argument("--no-open", action="store_true", help="Don't open it in the browser.")
    report_p.add_argument("--all", action="store_true", help="Build a report for every profile.")
    report_p.set_defaults(func=cmd_report)

    usage_p = sub.add_parser("usage", help="AI calls, tokens and cost over recent days")
    usage_p.add_argument("--days", type=int, default=30)
    usage_p.add_argument("--json", action="store_true")
    usage_p.set_defaults(func=cmd_usage)

    config_p = sub.add_parser("config", help="Show or change profile settings")
    config_sub = config_p.add_subparsers(dest="config_action")
    show_p = config_sub.add_parser("show", help="List settings and where each value comes from")
    show_p.add_argument("--json", action="store_true")
    set_p = config_sub.add_parser("set", help="Set a value in the profile file")
    set_p.add_argument("key")
    set_p.add_argument("value")
    set_p.add_argument("--force", action="store_true", help="Allow settings not in the list.")
    set_p.add_argument(
        "--shared", action="store_true", help="Save in the shared settings used by every profile."
    )
    unset_p = config_sub.add_parser("unset", help="Remove a value from the profile file")
    unset_p.add_argument("key")
    unset_p.add_argument("--shared", action="store_true", help="Remove from the shared settings.")
    config_sub.add_parser("path", help="Print the profile file path")
    config_p.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    config_p.set_defaults(func=cmd_config)

    goal_p = sub.add_parser("goal", help="Set or show what you're training for (any sport)")
    goal_sub = goal_p.add_subparsers(dest="goal_action")
    for name, helptext in (
        ("set", "Replace your goals with this one"),
        ("add", "Add another goal (e.g. a B race)"),
    ):
        gp = goal_sub.add_parser(name, help=helptext)
        gp.add_argument(
            "text", nargs="*", help='e.g. "Gran fondo 160 km, 2500 m climbing, June 14 2027"'
        )
        gp.add_argument("--priority", choices=["A", "B", "C", "a", "b", "c"], default=None)
        gp.add_argument("--no-ai", action="store_true", help="Use the built-in reader only.")
        gp.add_argument("--yes", action="store_true", help="Save without asking.")
    goal_sub.add_parser("show", help="Show your goals (default)")
    rm_p = goal_sub.add_parser("remove", help="Remove one goal by its number in `goal show`")
    rm_p.add_argument("number", type=int)
    goal_sub.add_parser("clear", help="Remove all saved goals (keeps a .bak copy)")
    goal_p.set_defaults(func=cmd_goal)

    sub.add_parser("profiles", help="List the people set up on this computer").set_defaults(
        func=cmd_profiles
    )
    use_p = sub.add_parser("use", help="Choose whose data commands use by default")
    use_p.add_argument("name")
    use_p.set_defaults(func=cmd_use)

    open_p = sub.add_parser("open", help="Open a folder in Finder (default: Reports)")
    open_p.add_argument(
        "what", nargs="?", default="reports", choices=["reports", "data", "settings", "home"]
    )
    open_p.set_defaults(func=cmd_open)

    migrate_p = sub.add_parser(
        "migrate", help="Move old-style profiles and data folders into ~/TrailTraining"
    )
    migrate_p.add_argument("--dry-run", action="store_true", help="Only show what would move.")
    migrate_p.add_argument("--yes", action="store_true", help="Don't ask for confirmation.")
    migrate_p.add_argument("--only", default=None, metavar="NAME", help="Migrate one profile.")
    migrate_p.set_defaults(func=cmd_migrate)

    completion_p = sub.add_parser("completion", help="Print a shell completion script")
    completion_p.add_argument("shell", choices=["bash", "zsh", "fish"])
    completion_p.set_defaults(func=cmd_completion)

    schedule_p = sub.add_parser("schedule", help="Run `today` automatically every morning")
    schedule_sub = schedule_p.add_subparsers(dest="schedule_action")
    install_p = schedule_sub.add_parser("install", help="Schedule a daily sync")
    install_p.add_argument("--time", default="06:30", help="HH:MM (default 06:30).")
    install_p.add_argument(
        "--all", action="store_true", help="One daily run covering every profile."
    )
    remove_p = schedule_sub.add_parser("remove", help="Remove the daily sync")
    remove_p.add_argument("--all", action="store_true", help="Remove the run covering everyone.")
    schedule_sub.add_parser("status", help="Show the schedule")
    schedule_p.set_defaults(func=cmd_schedule)

    connect_p = sub.add_parser("connect", help="Connect Strava step by step (start here)")
    connect_p.add_argument(
        "--force", action="store_true", help="Sign in again or switch to another account."
    )
    connect_p.add_argument(
        "--no-browser", action="store_true", help="Print links instead of opening them."
    )
    connect_p.set_defaults(func=cmd_connect)

    auth_p = sub.add_parser("auth-strava", help="Sign in to Strava again (`connect` guides you)")
    auth_p.add_argument(
        "--force", action="store_true", help="Force reauthorization even if a token exists."
    )
    auth_p.add_argument(
        "--no-browser",
        action="store_true",
        dest="no_browser",
        help="Print the authorization URL instead of opening it in your browser.",
    )
    auth_p.set_defaults(func=cmd_auth_strava)

    sub.add_parser("fetch-strava", help="Fetch activities from Strava").set_defaults(
        func=cmd_fetch_strava
    )
    sub.add_parser("fetch-garmin", help="Fetch/process data from Garmin").set_defaults(
        func=cmd_fetch_garmin
    )
    sub.add_parser("combine", help="Combine Garmin + Strava JSONs").set_defaults(func=cmd_combine)

    run_all_p = sub.add_parser(
        "run-all", help="Run full pipeline (auto: Garmin OR Intervals -> Strava -> Combine)"
    )
    _add_clean_args(run_all_p)
    run_all_p.add_argument(
        "--wellness-provider",
        default=None,
        choices=["auto", "garmin", "intervals"],
        help="Override wellness provider.",
    )
    run_all_p.set_defaults(func=cmd_run_all)

    coach_p = sub.add_parser(
        "coach", help="LLM coach analysis on combined_summary.json + formatted_personal_data.json"
    )
    coach_p.add_argument(
        "--prompt",
        default="training-plan",
        choices=["training-plan", "recovery-status", "meal-plan", "session-review", "race-fueling"],
    )
    _add_llm_model_args(coach_p)
    coach_p.add_argument("--days", type=int, default=None)
    coach_p.add_argument(
        "--plan-days",
        type=int,
        default=None,
        dest="plan_days",
        choices=[7, 14, 21, 28],
        help="Output plan duration in days (default: 7, or TRAILTRAINING_PLAN_DAYS env var).",
    )
    coach_p.add_argument("--max-chars", type=int, default=None)
    _add_plan_start_arg(coach_p)
    _add_goal_arg(coach_p)
    _add_lifestyle_notes_arg(coach_p)
    _add_input_output_args(
        coach_p,
        input_help="Directory containing the two JSON files. Default: prompting directory",
        output_help="Output file. Default: training-plan -> .json, others -> .md",
    )
    coach_p.add_argument(
        "--personal",
        default=None,
        help="Explicit path to formatted_personal_data.json (overrides --input)",
    )
    coach_p.add_argument(
        "--summary", default=None, help="Explicit path to combined_summary.json (overrides --input)"
    )
    coach_p.add_argument(
        "--style",
        default=None,
        choices=_STYLE_CHOICES,
        help="Sport profile for the coach (default: from your goal).",
    )
    coach_p.set_defaults(func=cmd_coach)

    eval_p = sub.add_parser(
        "eval-coach", help="Evaluate coach training-plan JSON output against constraints"
    )
    _add_input_output_args(
        eval_p,
        input_help="Path to coach_brief_training-plan.json",
        output_help="Optional path to write violations JSON",
    )
    eval_p.add_argument("--rollups", default=None, help="Optional path to combined_rollups.json")
    eval_p.add_argument(
        "--max-ramp-pct", type=float, default=_env_float("TRAILTRAINING_MAX_RAMP_PCT", 10.0)
    )
    eval_p.add_argument(
        "--max-consecutive-hard",
        type=int,
        default=_env_int("TRAILTRAINING_MAX_CONSEC_HARD", 2),
    )
    eval_p.add_argument(
        "--report", default=None, help="Optional path to write full scoring report JSON"
    )
    _add_soft_eval_args(eval_p)
    _add_goal_arg(eval_p)
    _add_lifestyle_notes_arg(eval_p)
    eval_p.set_defaults(func=cmd_eval_coach)

    revise_p = sub.add_parser(
        "revise-plan", help="Revise coach_brief_training-plan.json using eval_report.json"
    )
    _add_input_output_args(
        revise_p,
        input_help="Path to original coach_brief_training-plan.json",
        output_help="Output JSON path (default: <prompting_dir>/revised-plan.json)",
    )
    revise_p.add_argument("--report", default=None, help="Path to eval_report.json")
    revise_p.add_argument("--rollups", default=None, help="Optional path to combined_rollups.json")
    revise_p.add_argument(
        "--auto-reeval",
        action="store_true",
        dest="auto_reeval",
        help="After revising, immediately re-evaluate the revised plan.",
    )
    _add_llm_model_args(revise_p)
    _add_goal_arg(revise_p)
    _add_lifestyle_notes_arg(revise_p)
    revise_p.set_defaults(func=cmd_revise_plan)

    intervals_p = sub.add_parser(
        "fetch-intervals", help="Fetch sleep + resting HR from Intervals.icu"
    )
    intervals_p.add_argument("--oldest", default=None, help="YYYY-MM-DD (default: lookback window)")
    intervals_p.add_argument("--newest", default=None, help="YYYY-MM-DD (default: today)")
    intervals_p.set_defaults(func=cmd_fetch_intervals)

    run_all_int_p = sub.add_parser(
        "run-all-intervals", help="Run full pipeline (Intervals -> Strava -> Combine)"
    )
    _add_clean_args(run_all_int_p)
    run_all_int_p.set_defaults(func=cmd_run_all_intervals)

    forecast_p = sub.add_parser(
        "forecast", help="Readiness forecast + overreach risk (from combined_summary.json)"
    )
    _add_input_output_args(
        forecast_p,
        input_help="Directory containing combined_summary.json (default: prompting dir)",
        output_help="Output JSON path (default: <input>/readiness_and_risk_forecast.json)",
    )
    forecast_p.set_defaults(func=cmd_forecast)

    cycle_p = sub.add_parser(
        "run-training-cycle",
        help=(
            "Run the full planning workflow: fetch data -> forecast -> coach 28-day plan -> "
            "soft eval -> revise -> soft eval revised plan"
        ),
    )
    _add_clean_args(cycle_p)
    _add_llm_model_args(cycle_p)
    _add_goal_arg(cycle_p)
    _add_lifestyle_notes_arg(cycle_p)
    _add_soft_eval_args(cycle_p)
    cycle_p.add_argument("--days", type=int, default=None)
    cycle_p.add_argument("--max-chars", type=int, default=None)
    _add_plan_start_arg(cycle_p)
    cycle_p.add_argument(
        "--plan-days",
        type=int,
        default=28,
        dest="plan_days",
        choices=[7, 14, 21, 28],
        help="Output plan duration in days for the unified workflow (default: 28).",
    )
    cycle_p.add_argument(
        "--style",
        default=None,
        choices=_STYLE_CHOICES,
        help="Sport profile for the coach (default: from your goal).",
    )
    cycle_p.add_argument("--rollups", default=None, help="Optional path to combined_rollups.json")
    cycle_p.add_argument(
        "--max-ramp-pct", type=float, default=_env_float("TRAILTRAINING_MAX_RAMP_PCT", 10.0)
    )
    cycle_p.add_argument(
        "--max-consecutive-hard",
        type=int,
        default=_env_int("TRAILTRAINING_MAX_CONSEC_HARD", 2),
    )
    cycle_p.add_argument(
        "--wellness-provider",
        default=None,
        choices=["auto", "garmin", "intervals"],
        help="Where to fetch sleep/HRV/resting HR from (default: auto).",
    )
    # One soft-eval run per evaluation by default: half the AI cost of two runs.
    cycle_p.set_defaults(func=cmd_run_training_cycle, soft_eval_runs=1)

    ics_p = sub.add_parser(
        "plan-to-ics", help="Export most recent training plan to a .ics calendar file"
    )
    _add_input_output_args(
        ics_p,
        input_help="Prompting directory containing the plan JSON (default: prompting dir)",
        output_help="Output .ics path (default: <prompting_dir>/training-plan.ics)",
    )
    ics_p.add_argument(
        "--start-hour",
        type=_hour_of_day,
        default=7,
        dest="start_hour",
        help="Hour (0-23) for timed events to start (default: 7)",
    )
    ics_p.add_argument(
        "--timezone",
        default=None,
        dest="timezone_id",
        help="IANA timezone for events (e.g. 'Europe/Rome'). Default: floating local time.",
    )
    ics_p.add_argument(
        "--no-open",
        action="store_true",
        dest="no_open",
        help="Do not auto-open with Calendar.app after writing (macOS only)",
    )
    ics_p.add_argument(
        "--no-fuel",
        action="store_true",
        dest="no_fuel",
        help="Leave fueling notes out of the event descriptions.",
    )
    ics_p.set_defaults(func=cmd_plan_to_ics)

    return parser
