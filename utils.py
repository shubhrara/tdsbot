"""Shared parsing, serialisation, and configuration utilities."""

from __future__ import annotations

import json
import os
import re
from typing import Any

URL_PATTERN = re.compile(r"https?://[^\s<>\]\[\"']+", re.IGNORECASE)


def extract_urls(text: str) -> list[str]:
    """Extract de-duplicated HTTP(S) URLs in textual order."""
    return list(dict.fromkeys(match.rstrip(".,;:!?)") for match in URL_PATTERN.findall(text)))


def env(name: str, default: str = "") -> str:
    """Read a stripped environment variable."""
    return os.getenv(name, default).strip()


def log_url() -> str:
    """Return the configured public log URL, possibly empty."""
    return env("LOG_URL")


def json_safe(value: Any) -> Any:
    """Convert numpy/pandas scalar values into standard JSON values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except ValueError:
            pass
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return str(value)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating accidental surrounding code fences."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        parsed = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
