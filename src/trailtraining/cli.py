from __future__ import annotations

import argparse
import os

from trailtraining.commands.common import apply_profile
from trailtraining.commands.parser import build_parser
from trailtraining.util.logging_config import configure_logging

__all__ = ["main"]


def _preload_profile(argv: list[str] | None) -> None:
    """Load the profile .env before the full parser is built.

    Several option defaults (``--log-level``, ``--max-ramp-pct``,
    ``--max-consecutive-hard``) are read from the environment when the parser
    is built, so the profile has to be applied first for its values to count.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--profile", default=None)
    known, _rest = pre.parse_known_args(argv)
    from trailtraining.home import default_profile

    apply_profile(known.profile or default_profile())


def main(argv: list[str] | None = None) -> None:
    _preload_profile(argv)
    configure_logging(os.getenv("TRAILTRAINING_LOG_LEVEL", "INFO"))
    parser = build_parser()
    args = parser.parse_args(argv)

    apply_profile(args.profile)
    configure_logging(args.log_level)

    from trailtraining.llm.usage import set_context

    set_context(command=getattr(args, "command", None))

    args.func(args)


if __name__ == "__main__":
    main()
