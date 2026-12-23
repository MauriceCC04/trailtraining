from __future__ import annotations

import argparse
import contextlib
import logging
import sys
import webbrowser
from collections.abc import Callable
from datetime import date
from typing import Any

from trailtraining.commands.common import _run
from trailtraining.util.errors import ConfigError


def _loader() -> Callable[[], Any]:
    from trailtraining import config
    from trailtraining.chat.data import load_view

    paths = config.current().paths
    return lambda: load_view(
        paths.processing_directory, paths.prompting_directory, today=date.today()
    )


def answer_in_terminal(
    client: Any, view: Any, history: list[dict[str, str]], question: str
) -> dict[str, Any]:
    from trailtraining.chat.engine import ask

    done: dict[str, Any] = {}
    for event in ask(client, view, history, question):
        if event["type"] == "lookup":
            print(f"  (checking {event['text']})", file=sys.stderr, flush=True)
        elif event["type"] == "delta":
            print(event["text"], end="", flush=True)
        else:
            done = event
    print()
    return done


def cmd_chat(args: argparse.Namespace) -> None:
    def _inner() -> None:
        from trailtraining import config
        from trailtraining.chat.server import ChatServer
        from trailtraining.chat.store import ChatStore
        from trailtraining.home import current_profile
        from trailtraining.llm.shared import make_openrouter_client

        config.ensure_directories()
        logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request otherwise
        client = make_openrouter_client()  # fail now, not after the first question
        load = _loader()
        store = ChatStore(config.current().paths.base_dir / "chats")
        question = " ".join(getattr(args, "question", None) or []).strip()

        if question or getattr(args, "terminal", False):
            view = load()
            if notice := view.notice():
                print(f"⚠️  {notice}\n", file=sys.stderr)
            if question:
                answer_in_terminal(client, view, [], question)
                return
            if not sys.stdin.isatty():
                raise ConfigError(
                    message="--terminal needs a terminal to type in.",
                    hint='To ask one question: trailtraining chat "your question"',
                )
            print("Ask about your training. Press Enter on an empty line to stop.\n")
            chat_id = store.new_id()
            history: list[dict[str, str]] = []
            while True:
                try:
                    text = input("You: ").strip()
                except EOFError:
                    return
                if not text:
                    return
                print()
                done = answer_in_terminal(client, view, history, text)
                history += [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": done["text"]},
                ]
                store.add(chat_id, text, done["text"], done["lookups"])
                print()

        server = ChatServer(
            who=current_profile(), load=load, store=store, make_client=lambda: client
        )
        print(f"The chat is open at:\n\n  {server.url}\n")
        print("Keep this terminal open while you use it. Press Ctrl+C to stop.")
        if not getattr(args, "no_browser", False):
            with contextlib.suppress(Exception):  # depends on the desktop
                webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nChat stopped.")
        finally:
            server.close()

    _run(_inner)
