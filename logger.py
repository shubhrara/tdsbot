"""Append-only structured request logging."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class RunLogger:
    """Safely appends one JSON object per request to a JSONL file."""

    def __init__(self, path: str = "run.jsonl") -> None:
        self.path = Path(path)
        self._lock = asyncio.Lock()

    async def log_event(self, event: dict[str, Any]) -> None:
        """Write an event with an authoritative UTC timestamp."""
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        async with self._lock:
            await asyncio.to_thread(self._append, line)

    def _append(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)


_default_logger = RunLogger()


async def log_event(event: dict[str, Any]) -> None:
    """Convenience logger required by the application contract."""
    await _default_logger.log_event(event)
