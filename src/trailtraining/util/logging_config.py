from __future__ import annotations

import logging

# Detailed format, used with --log-level DEBUG.
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
# Compact format for normal use: the CLI's own output already says what is happening.
CONSOLE_FORMAT = "%(levelname)s: %(message)s"

# Libraries that log every HTTP request at INFO; only show them when debugging.
_NOISY_LOGGERS = ("httpx", "httpcore", "openai", "urllib3")


def configure_logging(level: str | int | None = None) -> None:
    raw_level = level if level is not None else "INFO"

    if isinstance(raw_level, int):
        numeric_level = raw_level
    else:
        normalized = str(raw_level).strip().upper()
        numeric_level = getattr(logging, normalized, logging.INFO)

    debug = numeric_level <= logging.DEBUG
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.NOTSET if debug else logging.WARNING)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    ours: list[logging.Handler] = [
        h for h in root_logger.handlers if getattr(h, "_trailtraining", False)
    ]
    if not root_logger.handlers:
        new_handler = logging.StreamHandler()
        new_handler._trailtraining = True  # type: ignore[attr-defined]
        root_logger.addHandler(new_handler)
        ours = [new_handler]

    for existing in root_logger.handlers:
        existing.setLevel(numeric_level)
    for handler in ours:
        handler.setFormatter(logging.Formatter(LOG_FORMAT if debug else CONSOLE_FORMAT))
