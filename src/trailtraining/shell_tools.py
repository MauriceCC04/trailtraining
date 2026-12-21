"""Shell completion scripts and the daily scheduled sync."""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from trailtraining.util.errors import ConfigError

# --- completion ---------------------------------------------------------------


def _subcommands(parser: argparse.ArgumentParser) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                opts = sorted(
                    {o for a in sub._actions for o in a.option_strings if o.startswith("--")}
                )
                out[name] = opts
    return out


def _global_options(parser: argparse.ArgumentParser) -> list[str]:
    return sorted({o for a in parser._actions for o in a.option_strings if o.startswith("--")})


def completion_script(shell: str, parser: argparse.ArgumentParser) -> str:
    subs = _subcommands(parser)
    commands = " ".join(sorted(subs))
    globals_ = " ".join(_global_options(parser))
    list_profiles_cmd = (
        'ls -d "${TRAILTRAINING_HOME:-$HOME/TrailTraining}"/*/ 2>/dev/null | xargs -n1 basename; '
        "ls $HOME/.trailtraining/profiles 2>/dev/null | sed 's/\\.env$//'"
    )

    if shell in {"bash", "zsh"}:
        cases = "\n".join(
            f'        {name}) opts="{" ".join(opts)}" ;;' for name, opts in sorted(subs.items())
        )
        script = f"""# trailtraining completion ({shell})
_trailtraining() {{
    local cur prev cmd opts i
    cur="${{COMP_WORDS[COMP_CWORD]}}"
    prev="${{COMP_WORDS[COMP_CWORD-1]}}"
    if [[ "$prev" == "--profile" ]]; then
        COMPREPLY=( $(compgen -W "$({list_profiles_cmd})" -- "$cur") )
        return
    fi
    cmd=""
    for ((i=1; i<COMP_CWORD; i++)); do
        case "${{COMP_WORDS[i]}}" in
            --profile|--log-level) ((i++)) ;;
            -*) ;;
            *) cmd="${{COMP_WORDS[i]}}"; break ;;
        esac
    done
    if [[ -z "$cmd" ]]; then
        COMPREPLY=( $(compgen -W "{commands} {globals_}" -- "$cur") )
        return
    fi
    case "$cmd" in
{cases}
        *) opts="" ;;
    esac
    COMPREPLY=( $(compgen -W "$opts" -- "$cur") )
}}
"""
        if shell == "zsh":
            script = "autoload -U +X bashcompinit && bashcompinit\n" + script
        return script + "complete -F _trailtraining trailtraining\n"

    if shell == "fish":
        lines = [
            "# trailtraining completion (fish)",
            "complete -c trailtraining -f",
            f"complete -c trailtraining -n __fish_use_subcommand -a '{commands}'",
            "complete -c trailtraining -l profile -x -a "
            "'(path basename $HOME/TrailTraining/*/ 2>/dev/null; "
            'ls $HOME/.trailtraining/profiles 2>/dev/null | string replace .env "")\'',
        ]
        for name, opts in sorted(subs.items()):
            for opt in opts:
                lines.append(
                    f"complete -c trailtraining -n '__fish_seen_subcommand_from {name}' -l {opt[2:]}"
                )
        return "\n".join(lines) + "\n"

    raise ConfigError(message=f"Unsupported shell: {shell}", hint="Use bash, zsh or fish.")


INSTALL_HINTS = {
    "bash": "echo 'eval \"$(trailtraining completion bash)\"' >> ~/.bashrc",
    "zsh": "echo 'eval \"$(trailtraining completion zsh)\"' >> ~/.zshrc",
    "fish": "trailtraining completion fish > ~/.config/fish/completions/trailtraining.fish",
}


# --- scheduled daily sync -----------------------------------------------------


def _executable() -> str:
    found = shutil.which("trailtraining")
    if found:
        return found
    argv0 = Path(sys.argv[0])
    if argv0.name.startswith("trailtraining") and argv0.exists():
        return str(argv0.resolve())
    raise ConfigError(
        message="Could not find the trailtraining command on your PATH.",
        hint="Install it with pipx (see README) so scheduled runs can find it.",
    )


def _home_override() -> dict[str, str]:
    """Scheduled runs don't see the shell, so pass on a custom TrailTraining folder."""
    raw = (os.environ.get("TRAILTRAINING_HOME") or "").strip()
    return {"TRAILTRAINING_HOME": str(Path(raw).expanduser().resolve())} if raw else {}


def _label(profile: str) -> str:
    return f"com.trailtraining.{profile}.daily"


def launchd_plist_path(profile: str) -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{_label(profile)}.plist"


def schedule_command(profile: str, *, all_profiles: bool = False) -> list[str]:
    if all_profiles:
        return [_executable(), "today", "--all", "--quiet", "--notify"]
    return [_executable(), "--profile", profile, "today", "--quiet", "--notify"]


def _parse_time(value: str) -> tuple[int, int]:
    try:
        hh, mm = value.split(":")
        hour, minute = int(hh), int(mm)
    except ValueError as err:
        raise ConfigError(
            message=f"Invalid time: {value!r}", hint="Use HH:MM, e.g. 06:30."
        ) from err
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ConfigError(message=f"Invalid time: {value!r}", hint="Use HH:MM, e.g. 06:30.")
    return hour, minute


def install_schedule(profile: str, at: str, *, log_dir: Path, all_profiles: bool = False) -> str:
    hour, minute = _parse_time(at)
    command = schedule_command(profile, all_profiles=all_profiles)
    if all_profiles:
        profile = "all"
    log_dir.mkdir(parents=True, exist_ok=True)

    if sys.platform == "darwin":
        path = launchd_plist_path(profile)
        path.parent.mkdir(parents=True, exist_ok=True)
        plist = {
            "Label": _label(profile),
            "ProgramArguments": command,
            "StartCalendarInterval": {"Hour": hour, "Minute": minute},
            "StandardOutPath": str(log_dir / "schedule.log"),
            "StandardErrorPath": str(log_dir / "schedule.log"),
            "EnvironmentVariables": {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                **_home_override(),
            },
            "RunAtLoad": False,
        }
        with path.open("wb") as f:
            plistlib.dump(plist, f)
        domain = f"gui/{os.getuid()}"
        subprocess.run(
            ["launchctl", "bootout", domain, str(path)], check=False, capture_output=True
        )
        result = subprocess.run(
            ["launchctl", "bootstrap", domain, str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return (
                f"Wrote {path}, but launchctl could not load it ({result.stderr.strip()}). "
                f"Load it with: launchctl bootstrap {domain} {path}"
            )
        return f"Daily sync scheduled at {hour:02d}:{minute:02d} (launchd job {_label(profile)})."

    if shutil.which("crontab"):
        marker = f"# trailtraining:{profile}"
        line = (
            f"{minute} {hour} * * * "
            + "".join(f"{k}={_shell_quote(v)} " for k, v in _home_override().items())
            + " ".join(_shell_quote(c) for c in command)
            + f" >> {_shell_quote(str(log_dir / 'schedule.log'))} 2>&1 {marker}"
        )
        existing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
        kept = (
            [ln for ln in existing.stdout.splitlines() if not ln.endswith(marker)]
            if existing.returncode == 0
            else []
        )
        subprocess.run(
            ["crontab", "-"], input="\n".join([*kept, line]) + "\n", text=True, check=True
        )
        return f"Daily sync scheduled at {hour:02d}:{minute:02d} (crontab)."

    return (
        "Automatic scheduling isn't supported here. Run this daily with your system's scheduler:\n  "
        + " ".join(command)
    )


def remove_schedule(profile: str) -> str:
    if sys.platform == "darwin":
        path = launchd_plist_path(profile)
        if not path.exists():
            return "No daily sync is scheduled."
        subprocess.run(
            ["launchctl", "bootout", f"gui/{os.getuid()}", str(path)],
            check=False,
            capture_output=True,
        )
        path.unlink()
        return "Daily sync removed."
    if shutil.which("crontab"):
        marker = f"# trailtraining:{profile}"
        existing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
        if existing.returncode != 0 or not any(
            ln.endswith(marker) for ln in existing.stdout.splitlines()
        ):
            return "No daily sync is scheduled."
        kept = [ln for ln in existing.stdout.splitlines() if not ln.endswith(marker)]
        subprocess.run(["crontab", "-"], input="\n".join(kept) + "\n", text=True, check=True)
        return "Daily sync removed."
    return "No daily sync is scheduled."


def schedule_status(profile: str) -> Optional[str]:
    if sys.platform == "darwin":
        path = launchd_plist_path(profile)
        if not path.exists():
            return None
        with path.open("rb") as f:
            data = plistlib.load(f)
        when = data.get("StartCalendarInterval") or {}
        return f"Daily at {int(when.get('Hour', 0)):02d}:{int(when.get('Minute', 0)):02d} ({path})"
    if shutil.which("crontab"):
        marker = f"# trailtraining:{profile}"
        existing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
        for line in existing.stdout.splitlines():
            if line.endswith(marker):
                minute, hour = line.split()[:2]
                return f"Daily at {int(hour):02d}:{int(minute):02d} (crontab)"
    return None


def _shell_quote(value: str) -> str:
    import shlex

    return shlex.quote(value)
