"""Safe public dataset downloading and pandas loading."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any

import httpx
import pandas as pd


@dataclass
class DownloadedDataset:
    """A loaded public dataset and useful provenance."""

    url: str
    frame: pd.DataFrame
    content_type: str


async def download_dataset(url: str, max_bytes: int = 25_000_000) -> DownloadedDataset:
    """Download one public tabular resource and parse it into a dataframe."""
    timeout = httpx.Timeout(30.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        async with client.stream("GET", url, headers={"User-Agent": "TDS-Data-Analyst-Bot/1.0"}) as response:
            response.raise_for_status()
            chunks: list[bytes] = []
            size = 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError(f"Dataset exceeds {max_bytes} byte limit")
                chunks.append(chunk)
            raw = b"".join(chunks)
    content_type = response.headers.get("content-type", "").lower()
    return DownloadedDataset(url=url, frame=_load_frame(raw, url, content_type), content_type=content_type)


def _load_frame(raw: bytes, url: str, content_type: str) -> pd.DataFrame:
    lower_url = url.lower().split("?")[0]
    if any(suffix in lower_url for suffix in (".xlsx", ".xls")) or "spreadsheet" in content_type:
        return pd.read_excel(io.BytesIO(raw))
    text = _decode(raw)
    if lower_url.endswith(".json") or "json" in content_type:
        parsed = json.loads(text)
        is_tabular = False
        if isinstance(parsed, dict):
            if "columns" in parsed and "data" in parsed:
                is_tabular = True
            elif parsed and all(isinstance(v, dict) for v in parsed.values()):
                is_tabular = True
            elif parsed and all(isinstance(v, (list, tuple)) for v in parsed.values()) and len(set(len(v) for v in parsed.values())) == 1:
                is_tabular = True
        if isinstance(parsed, dict) and not is_tabular:
            return pd.DataFrame([parsed])
        return pd.read_json(io.StringIO(text))
    if lower_url.endswith(".tsv") or "tab-separated" in content_type:
        return pd.read_csv(io.StringIO(text), sep="\t")
    try:
        return pd.read_csv(io.StringIO(text))
    except Exception:
        try:
            return pd.read_csv(io.StringIO(text), sep=None, engine="python")
        except Exception:
            try:
                return pd.read_csv(io.StringIO(text), sep=",")
            except Exception:
                raise


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode dataset")


async def download_all(urls: list[str], max_bytes: int) -> list[DownloadedDataset]:
    """Download URLs sequentially, retaining URL-specific failure information."""
    results: list[DownloadedDataset] = []
    for url in urls:
        results.append(await download_dataset(url, max_bytes))
    return results


def load_inline_table(text: str) -> DownloadedDataset | None:
    """Best-effort parsing of CSV/TSV/JSON included directly in a message."""
    stripped = text.strip()
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            return DownloadedDataset("inline-message", pd.read_json(io.StringIO(stripped)), "application/json")
        except ValueError:
            return None
    lines = [line for line in stripped.splitlines() if line.strip()]
    table_lines = [line for line in lines if "," in line or "\t" in line]
    if len(table_lines) < 2:
        return None
    try:
        frame = pd.read_csv(io.StringIO("\n".join(table_lines)), sep=None, engine="python")
        return DownloadedDataset("inline-message", frame, "text/plain") if len(frame.columns) > 1 else None
    except (pd.errors.ParserError, UnicodeDecodeError):
        return None
