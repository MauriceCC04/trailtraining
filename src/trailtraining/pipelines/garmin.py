# garmin_pipeline.py
"""
Pipeline script to run all garmin data processing steps in order.
"""

import os
import shutil
import subprocess
import sys

from trailtraining.data import garmin as garmin_processing
from trailtraining.pipelines import download_garmin_data
from trailtraining.util.errors import ConfigError, ExternalServiceError


def main() -> None:
    print("Starting Garmin data processing pipeline...")

    # Profile-specific HOME for GarminDb so auth/session/cache can't leak across users
    from trailtraining.home import garmin_dir

    gdb_home = garmin_dir() / "garmindb_home"
    gdb_home.mkdir(parents=True, exist_ok=True)

    # Write active GarminDb config under the profile-specific HOME
    download_garmin_data.write_config(active_home=gdb_home)

    print("Updating Garmin data...")
    script = (
        os.environ.get("GARMINGDB_CLI")
        or shutil.which("garmindb_cli")
        or shutil.which("garmindb_cli.py")
    )

    if not script:
        raise ConfigError(
            message="GarminDb isn't installed (needed to download from Garmin Connect).",
            hint="Run `pip install garmindb` in the same environment, or set "
            "GARMINGDB_CLI=/full/path/to/garmindb_cli.",
        )

    args = ["--all", "--download", "--import", "--analyze", "--latest"]

    # If we found a .py CLI, run it via Python for portability.
    cmd = ([sys.executable, script] if str(script).endswith(".py") else [script]) + args

    # IMPORTANT: run GarminDb with isolated HOME
    env = os.environ.copy()
    env["HOME"] = str(gdb_home)
    env.setdefault("XDG_CONFIG_HOME", str(gdb_home / ".config"))
    env.setdefault("XDG_CACHE_HOME", str(gdb_home / ".cache"))

    # When our own output is being captured (`today`), keep GarminDb's log out of it too.
    quiet = sys.stdout is not sys.__stdout__
    result = subprocess.run(
        cmd,
        check=False,
        env=env,
        capture_output=quiet,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        lines = ((result.stderr or "") + (result.stdout or "")).strip().splitlines()
        raise ExternalServiceError(
            message=f"The Garmin download failed (exit code {result.returncode}).",
            hint=(lines[-1][:300] if lines else "See the GarminDb messages above.")
            + " Check GARMIN_EMAIL and GARMIN_PASSWORD, and that you can sign in to Garmin Connect.",
        )

    print("processing Garmin data...")
    garmin_processing.main()


if __name__ == "__main__":
    main()
