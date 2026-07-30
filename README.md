# IIT Madras TDS Data Analyst Telegram Bot

Telegram webhook bot that accepts analysis questions, inline tabular data, and public CSV, TSV, JSON, Excel, or text dataset URLs. Every Telegram reply is exactly one JSON object with `answer` and `log_url`.

## Local setup

1. Create a Telegram bot with [BotFather](https://t.me/BotFather) and copy its token.
2. Copy `.env.example` to `.env` and set all relevant values. `LOG_URL` should be a public URL where your deployed `run.jsonl` is available.
3. Install and run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

`OPENAI_BASE_URL` supports any OpenAI-compatible API. Do not commit `.env`.

## Render deployment

1. Push this directory to a Git repository and create a Render **Web Service** from it; `render.yaml` supplies the build/start commands.
2. Set `TELEGRAM_BOT_TOKEN`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, `LOG_URL`, and a long random `TELEGRAM_WEBHOOK_SECRET` in Render's environment settings.
3. Set `PUBLIC_BASE_URL` to the final HTTPS Render URL, for example `https://your-service.onrender.com`.
4. Redeploy. At startup the application registers `https://your-service.onrender.com/telegram/webhook` with Telegram. Telegram's webhook secret header is validated before processing.

Render's filesystem is ephemeral. For a production-grade persistent public audit log, route `run.jsonl` to durable storage or expose it through your deployment process, then set `LOG_URL` to that public object URL. The bot always overwrites any model-supplied log URL with the configured value.

## Design notes

Only the last ten user messages are kept per chat, and the model receives that history to interpret the latest request. Dataset operations are declarative and allow-listed; the model never executes generated Python. `run.jsonl` contains one structured audit record per request, including failures.
