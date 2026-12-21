"""`trailtraining goal`: set, add, show and remove structured training goals."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from datetime import date
from typing import Optional

from trailtraining.commands.common import _run
from trailtraining.goal import Goal


def _cmd() -> str:
    profile = os.getenv("TRAILTRAINING_PROFILE", "default")
    return "trailtraining" if profile == "default" else f"trailtraining --profile {profile}"


def _structure(
    text: str,
    *,
    use_ai: bool,
    interactive: bool,
    input_fn: Callable[[str], str],
    today: date,
) -> Goal:
    from trailtraining.goal import extract_goal_with_ai, parse_goal_text

    if not use_ai:
        return parse_goal_text(text, today=today)
    try:
        goal, questions = extract_goal_with_ai(text, today=today)
    except Exception as exc:
        print(f"(Couldn't use the AI to read the goal: {exc}. Using the built-in reader.)")
        return parse_goal_text(text, today=today)
    if questions and interactive:
        print("A few questions so the plan fits (press Enter to skip):")
        answers = []
        for q in questions:
            a = input_fn(f"  {q} ").strip()
            if a:
                answers.append(f"{q} {a}")
        if answers:
            fuller = text.rstrip(". ") + ". " + " ".join(answers)
            try:
                goal, _ = extract_goal_with_ai(fuller, today=today)
                goal.text = fuller
            except Exception as exc:
                print(f"(Couldn't re-read the goal: {exc}. Keeping the first version.)")
    return goal


def set_or_add_goal(
    text: str,
    *,
    add: bool,
    priority: Optional[str],
    use_ai: bool,
    assume_yes: bool,
    input_fn: Callable[[str], str] = input,
    interactive: Optional[bool] = None,
    today: Optional[date] = None,
) -> Optional[str]:
    """Structure the goal, confirm it, save it. Returns the saved path (None if cancelled)."""
    from trailtraining.goal import describe_goal, load_goals, save_goals
    from trailtraining.util.errors import ConfigError

    today = today or date.today()
    interactive = sys.stdin.isatty() if interactive is None else interactive
    text = (text or "").strip()
    if not text:
        if not interactive:
            raise ConfigError(
                message="No goal given.",
                hint=f'Run `{_cmd()} goal set "Marathon in April, sub 3:45, 6 h/week"`.',
            )
        text = input_fn("Describe your goal (sport, event, date, target, hours per week): ").strip()
        if not text:
            print("Nothing changed.")
            return None

    while True:
        goal = _structure(
            text,
            use_ai=use_ai,
            interactive=interactive and not assume_yes,
            input_fn=input_fn,
            today=today,
        )
        if priority:
            goal.priority = priority.upper()
        print("\nThis is how the coach will read your goal:")
        print("\n".join(describe_goal(goal, today=today)))
        if goal.is_past(today):
            print("    ⚠️  That date has already passed.")
        if assume_yes:
            break
        if not interactive:
            raise ConfigError(
                message="Confirmation needed.",
                hint="Rerun with --yes to save without a prompt.",
            )
        answer = input_fn("\nSave it? [Y]es / [e]dit / [n]o: ").strip().lower()
        if answer in {"", "y", "yes"}:
            break
        if answer in {"e", "edit"}:
            new = input_fn("Describe it again: ").strip()
            text = new or text
            continue
        print("Nothing changed.")
        return None

    existing = load_goals(today=today)
    goals = list(existing.goals) if add and existing.source == "file" else []
    if add and existing.source == "settings":
        goals = list(existing.goals)  # keep the settings goal as part of the new file
    goals.append(goal)
    path = save_goals(goals)
    print(f"\n✅ Saved to {path}")
    if (os.getenv("TRAILTRAINING_PRIMARY_GOAL") or "").strip():
        print("   (This replaces TRAILTRAINING_PRIMARY_GOAL from your settings.)")
    print(f"Next: `{_cmd()} coach --prompt training-plan` writes a plan for it.")
    return str(path)


def cmd_goal(args: argparse.Namespace) -> None:
    from trailtraining.goal import describe_goal, load_goals, save_goals

    def _inner() -> None:
        action = getattr(args, "goal_action", None) or "show"
        today = date.today()
        if action in {"set", "add"}:
            set_or_add_goal(
                " ".join(getattr(args, "text", None) or []),
                add=action == "add",
                priority=getattr(args, "priority", None),
                use_ai=not getattr(args, "no_ai", False),
                assume_yes=getattr(args, "yes", False),
            )
            return

        goals = load_goals(today=today)
        if action == "show":
            if not goals:
                print("No goal set.")
                print(f'Set one: {_cmd()} goal set "Gran fondo 160 km, June 2027, 8 h/week"')
                return
            if goals.source == "settings":
                print(
                    "From TRAILTRAINING_PRIMARY_GOAL in your settings (read by the built-in reader):"
                )
            main = goals.main(today)
            for i, g in enumerate(goals.goals, 1):
                lines = describe_goal(g, today=today)
                tag = "  <- main goal" if g is main else ""
                print(f"{i}. {lines[0]}{tag}")
                print("\n".join(lines[1:]))
            if goals.source == "settings":
                print(
                    f'\nTo save a structured goal (and let the AI read it): {_cmd()} goal set "..."'
                )
            if main is None:
                print(f'\nAll goals are in the past. Set a new one: {_cmd()} goal set "..."')
            return

        if action == "remove":
            if goals.source != "file":
                print("Nothing to remove (no saved goals).")
                return
            idx = int(args.number) - 1
            if not 0 <= idx < len(goals.goals):
                print(f"There is no goal {args.number}; run `{_cmd()} goal show` to see the list.")
                raise SystemExit(1)
            removed = goals.goals.pop(idx)
            save_goals(goals.goals)
            print(f"Removed: {removed.title()}")
            return

        if action == "clear":
            from trailtraining.goal import goals_path

            path = goals_path()
            if path.exists():
                backup = path.with_name(path.name + ".bak")
                path.replace(backup)
                print(f"Goals cleared (backup kept at {backup}).")
            else:
                print("No saved goals.")

    _run(_inner)
