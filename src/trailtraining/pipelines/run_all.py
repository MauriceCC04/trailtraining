import logging
import os
import shutil
from datetime import date
from pathlib import Path
from typing import Optional

from trailtraining import activity_source, config
from trailtraining.data import combine as combine_jsons
from trailtraining.pipelines import strava as strava_pipeline
from trailtraining.providers import intervals_ready, resolve_wellness_provider

log = logging.getLogger(__name__)


def _clean_directory(directory: str) -> None:
    if not os.path.isdir(directory):
        return
    for name in os.listdir(directory):
        p = os.path.join(directory, name)
        try:
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
        except FileNotFoundError:
            pass


def _backup_and_clean(directory: Path, backup_root: Path) -> None:
    """Empty a folder, keeping its last contents as one backup."""
    if not directory.is_dir() or not any(directory.iterdir()):
        return
    backup = backup_root / directory.name
    if backup.exists():
        _clean_directory(str(backup))
    shutil.copytree(directory, backup, dirs_exist_ok=True)
    _clean_directory(str(directory))
    print(f"Cleared {directory} (backup: {backup})")


def _detect_provider(explicit: Optional[str] = None) -> str:
    return resolve_wellness_provider(explicit).provider


def main(
    *,
    clean: bool = False,
    clean_processing: bool = False,
    clean_prompting: bool = False,
    wellness_provider: Optional[str] = None,
) -> None:
    runtime = config.current()
    config.ensure_directories(runtime)
    paths = runtime.paths

    if clean:
        clean_processing = True
        clean_prompting = True

    if clean_processing:
        _backup_and_clean(paths.processing_directory, paths.base_dir / "backup")
    if clean_prompting:
        _backup_and_clean(paths.prompting_directory, paths.base_dir / "backup")

    provider = _detect_provider(wellness_provider)
    log.info("Selected wellness provider: %s", provider)

    if provider == "garmin":
        from trailtraining.pipelines import garmin as garmin_pipeline

        garmin_pipeline.main()
        if intervals_ready():  # sleep from Garmin, activities from Intervals.icu
            from trailtraining.pipelines import intervals as intervals_pipeline

            intervals_pipeline.save_activities(date.today().isoformat())
    else:
        from trailtraining.pipelines import intervals as intervals_pipeline

        intervals_pipeline.main()

    source = activity_source.resolve(paths.processing_directory)
    if source.name == "strava":
        strava_pipeline.main()
    combine_jsons.main()

    log.info("All pipelines completed successfully.")
