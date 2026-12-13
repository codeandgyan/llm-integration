# LLM Integration

FastAPI boilerplate for an LLM integration layer. Settings, logging, and one shared HTTP client are in place. `GET /health` reports that the process is up. The app boots without provider API keys.

## Setup

```bash
uv sync
```

Copy `.env.example` to `.env` and set the keys for the providers you use. The app boots without those keys.

## Run

```bash
uv run uvicorn app.main:app --reload
```

`GET /health` returns 200 when the process is up.

## Test

```bash
uv run pytest
```
