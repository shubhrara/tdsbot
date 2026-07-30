"""LLM planning and answer composition with OpenAI-compatible APIs."""

from __future__ import annotations

import json
from typing import Any

from openai import AsyncOpenAI

from utils import env, parse_json_object

PLANNER_PROMPT = """You are a careful request classifier and data-analysis planner. Answer only the latest user message.
Use prior messages only as context. Classify simple arithmetic (including percentages and square roots) and
general-knowledge requests as direct. Use analysis only when the request actually requires one of the
supplied datasets. If no dataset schemas are supplied, always choose direct. Create JSON only with keys:
mode (direct or analysis), dataset (zero-based index), operations (array), response_shape.
Each operation is one of select, filter, groupby, aggregate, sort, head, unique, correlation,
pivot, merge, date_parse. Include only needed parameters: columns, column, by, agg, value,
operator, n, ascending, left_on, right_on, other_dataset, index, values, format.
Never invent a calculation. If no dataset is needed, choose direct."""

ANSWER_PROMPT = """You answer the latest user message. When computed_results are supplied for a
dataset-analysis request, use them as the sole source for claims derived from that dataset. When
computed_results are null, answer the request directly: calculate simple arithmetic yourself and answer
general-knowledge questions using your own knowledge. Do not claim that results are unavailable merely
because computed_results are null. Return one JSON object only: {\"answer\": <value>}. The answer value
may be a string, number, list, or object. Do not include log_url, markdown, or commentary."""


class LLM:
    """Thin wrapper around an OpenAI-compatible chat-completions endpoint."""

    def __init__(self) -> None:
        api_key = env("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        self.client = AsyncOpenAI(api_key=api_key, base_url=env("OPENAI_BASE_URL") or None)
        self.model = env("OPENAI_MODEL")
        if not self.model:
            raise RuntimeError("OPENAI_MODEL is not configured")

    async def _ask(self, system: str, payload: dict[str, Any]) -> str:
        completion = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": json.dumps(payload, default=str)}],
            response_format={"type": "json_object"},
        )
        return completion.choices[0].message.content or "{}"

    async def plan(self, history: list[str], datasets: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
        """Request a constrained execution plan."""
        raw = await self._ask(PLANNER_PROMPT, {"conversation": history, "datasets": datasets})
        return parse_json_object(raw) or {"mode": "direct", "operations": []}, raw

    async def answer(self, history: list[str], results: Any) -> tuple[Any, str]:
        """Compose a JSON-safe answer grounded in analysis output."""
        raw = await self._ask(ANSWER_PROMPT, {"conversation": history, "computed_results": results})
        parsed = parse_json_object(raw)
        if parsed is None or "answer" not in parsed:
            raise ValueError("LLM returned no answer field")
        return parsed["answer"], raw
