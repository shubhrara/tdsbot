"""Bounded, in-process conversation memory for Telegram chats."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class Message:
    """A single user message retained as conversation context."""

    text: str
    received_at: str


class ConversationMemory:
    """Stores only the most recent messages for each chat."""

    def __init__(self, limit: int = 10) -> None:
        self._limit = limit
        self._messages: dict[int, deque[Message]] = defaultdict(lambda: deque(maxlen=limit))
        self._lock = asyncio.Lock()

    async def add(self, chat_id: int, text: str) -> list[Message]:
        """Append a message and return the resulting bounded history."""
        async with self._lock:
            self._messages[chat_id].append(
                Message(text=text, received_at=datetime.now(timezone.utc).isoformat())
            )
            return list(self._messages[chat_id])
