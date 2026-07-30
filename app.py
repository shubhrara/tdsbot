"""FastAPI webhook application for the TDS Data Analyst Telegram Bot."""

from __future__ import annotations

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from telegram import Update
from telegram.ext import Application, ApplicationBuilder, CommandHandler, MessageHandler, filters

from logger import RunLogger
from memory import ConversationMemory
from telegram_handler import BotService
from utils import env

from fastapi.responses import FileResponse
import os

load_dotenv()
telegram_app: Application | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Start and stop the Telegram dispatcher without polling."""
    global telegram_app
    token = env("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not configured")
    service = BotService(ConversationMemory(limit=10), RunLogger("run.jsonl"))
    telegram_app = ApplicationBuilder().token(token).build()
    telegram_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, service.on_message))
    await telegram_app.initialize()
    await telegram_app.start()
    public_url = env("PUBLIC_BASE_URL").rstrip("/")
    if public_url:
        await telegram_app.bot.set_webhook(url=f"{public_url}/telegram/webhook", secret_token=env("TELEGRAM_WEBHOOK_SECRET") or None, allowed_updates=["message"])
    try:
        yield
    finally:
        if telegram_app is not None:
            await telegram_app.stop()
            await telegram_app.shutdown()


app = FastAPI(title="TDS Data Analyst Telegram Bot", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    """Render health check."""
    return {"status": "ok"}

@app.get("/run.jsonl")
async def run_log():
    if os.path.exists("run.jsonl"):
        return FileResponse(
            "run.jsonl",
            media_type="application/json",
            filename="run.jsonl",
        )
    return {"detail": "Log file not found"}

@app.post("/telegram/webhook")
async def telegram_webhook(request: Request, x_telegram_bot_api_secret_token: str | None = Header(default=None)) -> dict[str, bool]:
    """Validate and dispatch an incoming Telegram webhook update."""
    secret = env("TELEGRAM_WEBHOOK_SECRET")
    if secret and x_telegram_bot_api_secret_token != secret:
        raise HTTPException(status_code=403, detail="Invalid webhook secret")
    if telegram_app is None:
        raise HTTPException(status_code=503, detail="Bot is starting")
    update = Update.de_json(await request.json(), telegram_app.bot)
    await telegram_app.process_update(update)
    return {"ok": True}
