"""Saved conversations: one private file each in <data folder>/chats."""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


class ChatStore:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def _path(self, chat_id: str) -> Path:
        if not _ID.match(chat_id):
            raise KeyError(chat_id)
        return self.folder / f"{chat_id}.json"

    def new_id(self) -> str:
        return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"

    def load(self, chat_id: str) -> Optional[dict[str, Any]]:
        try:
            data = json.loads(self._path(chat_id).read_text(encoding="utf-8"))
        except (KeyError, OSError, ValueError):
            return None
        return data if isinstance(data, dict) and isinstance(data.get("messages"), list) else None

    def add(self, chat_id: str, question: str, answer: str, lookups: list[str]) -> None:
        chat = self.load(chat_id) or {
            "id": chat_id,
            "title": " ".join(question.split())[:70],
            "messages": [],
        }
        chat["updated"] = datetime.now().isoformat(timespec="seconds")
        chat["messages"] += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer, "lookups": lookups},
        ]
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(chat_id)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(chat, f, ensure_ascii=False)
        os.replace(tmp, path)

    def list(self) -> list[dict[str, str]]:
        chats = []
        for path in self.folder.glob("*.json") if self.folder.is_dir() else ():
            if chat := self.load(path.stem):
                chats.append(
                    {
                        "id": path.stem,
                        "title": str(chat.get("title") or "Untitled"),
                        "updated": str(chat.get("updated") or ""),
                    }
                )
        return sorted(chats, key=lambda c: c["updated"], reverse=True)

    def delete(self, chat_id: str) -> None:
        with contextlib.suppress(KeyError, FileNotFoundError):
            self._path(chat_id).unlink()
