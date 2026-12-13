# LLM Integration

FastAPI app that routes chat requests through a provider registry. Settings, logging, and one shared HTTP client are in place. The app boots without provider API keys. Ollama is always registered and calls `{OLLAMA_BASE_URL}/v1` (default `http://localhost:11434/v1`) with no API key. Groq is registered when `GROQ_API_KEY` is set, and chat requests for Groq return 503 until that key is present. OpenRouter is registered when `OPENROUTER_API_KEY` is set and calls `OPENROUTER_BASE_URL` (default `https://openrouter.ai/api/v1`). `OPENROUTER_SITE_URL` and `OPENROUTER_APP_NAME`, when set, are sent as `HTTP-Referer` and `X-Title`. Chat requests for OpenRouter return 503 until the key is present.

## Setup

```bash
uv sync
cp .env.example .env
```

Then set the keys in `.env` for the providers you use. The app boots without those keys.

## Run

```bash
uv run uvicorn app.main:app --reload
```

`GET /health` returns 200 when the process is up.

## API

- `GET /health` — the process is up.
- `GET /v1/providers` — registered provider names.
- `POST /v1/chat` — JSON body with `messages` and optional `provider` and `model`. Omitted values use the configured defaults. `messages` must contain at least one item, and each `role` is `system`, `user`, or `assistant`. The response is one JSON object with the full assistant text.
- `POST /v1/chat/stream` — the same JSON body. The response is Server-Sent Events: one `data: {"content": "..."}` event per text chunk, then `data: {"done": true}`.

Unknown providers return 404. A registered provider that is missing credentials returns 503. Provider failures, including timeouts, return 502. Each of those responses uses `error`, `message`, and `provider`. The stream endpoint uses those same statuses when the failure happens before the first event.

## Test

```bash
uv run pytest
```
