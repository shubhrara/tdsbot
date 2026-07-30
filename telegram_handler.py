"""Telegram update processing and exact JSON replies."""

from __future__ import annotations

import json
import os
from typing import Any

from telegram import Update
from telegram.ext import ContextTypes

from analysis import describe_datasets, execute_plan
from downloader import download_all, load_inline_table
from logger import RunLogger
from memory import ConversationMemory
from planner import LLM
from utils import env, extract_urls, json_safe, log_url


class BotService:
    """Coordinates memory, datasets, LLM planning, analysis, and observability."""

    def __init__(self, memory: ConversationMemory, logger: RunLogger) -> None:
        self.memory = memory
        self.logger = logger

    async def handle_text(self, chat_id: int, text: str) -> dict[str, Any]:
        """Process one message while returning the required stable envelope."""
        history = await self.memory.add(chat_id, text)
        history_text = [item.text for item in history]
        urls = extract_urls(text)
        downloaded: list[Any] = []
        plan: dict[str, Any] = {}
        analysis_steps: list[dict[str, Any]] = []
        prompt_summary: dict[str, Any] = {}
        raw_response = ""
        try:
            if urls:
                downloaded = await download_all(urls, int(env("MAX_DOWNLOAD_BYTES", "25000000")))
            inline = load_inline_table(text)
            if inline is not None:
                downloaded.append(inline)
            schemas = describe_datasets(downloaded)
            llm = LLM()
            plan, planner_raw = await llm.plan(history_text, schemas)
            prompt_summary = {"history_count": len(history_text), "dataset_schemas": schemas, "plan": plan}
            results: Any = None
            if plan.get("mode") == "analysis" or plan.get("operations"):
                results, analysis_steps = execute_plan(plan, downloaded)
            answer, raw_response = await llm.answer(history_text, results)
            reply = {"answer": json_safe(answer), "log_url": log_url()}
            await self.logger.log_event({"chat_id": chat_id, "incoming_message": text, "conversation": history_text, "downloaded_urls": urls, "analysis_steps": analysis_steps, "llm_prompt": prompt_summary, "llm_response": {"planner": planner_raw, "answer": raw_response}, "final_reply": reply})
            return reply
        except Exception as exc:  # The Telegram endpoint must remain resilient.
            reply = {"answer": "Unable to determine answer", "log_url": log_url()}
            await self.logger.log_event({"chat_id": chat_id, "incoming_message": text, "conversation": history_text, "downloaded_urls": urls, "analysis_steps": analysis_steps, "llm_prompt": prompt_summary, "llm_response": raw_response, "final_reply": reply, "errors": str(exc)})
            return reply

    async def on_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Reply to a Telegram text update with exactly one JSON object."""
        if update.effective_chat is None or update.effective_message is None:
            return
        text = update.effective_message.text
        if not text:
            return
        reply = await self.handle_text(update.effective_chat.id, text)
        
        await update.effective_message.reply_text(
            json.dumps(reply, ensure_ascii=False, separators=(",", ":")),
            disable_web_page_preview=True,
        )        