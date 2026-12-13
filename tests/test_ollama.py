import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings
from app.main import create_app

_USER_CONTENT = "Please briefly explain the importance of fast AI inference."


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "groq_api_key": "",
        "openrouter_api_key": "",
        "openrouter_site_url": "",
        "openrouter_app_name": "",
        "log_level": "WARNING",
        "http_timeout_seconds": 5,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


@asynccontextmanager
async def _running(application: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def _completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": content}}]},
    )


async def test_ollama_is_registered_without_provider_keys() -> None:
    application = create_app(_settings())

    async with _running(application) as client:
        response = await client.get("/v1/providers")

    assert response.status_code == 200
    assert response.json() == {"providers": ["ollama"]}


async def test_ollama_chat_posts_the_chat_completions_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content.decode())
        return _completion("Fast inference keeps responses interactive.")

    application = create_app(
        _settings(),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        with caplog.at_level("INFO", logger="app.inference"):
            response = await client.post(
                "/v1/chat",
                json={
                    "provider": "ollama",
                    "messages": [{"role": "user", "content": _USER_CONTENT}],
                },
            )

    assert response.status_code == 200
    assert response.json() == {
        "provider": "ollama",
        "model": "llama3.2",
        "content": "Fast inference keeps responses interactive.",
    }
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    headers = seen["headers"]
    assert isinstance(headers, dict)
    assert "authorization" not in headers
    assert headers["content-type"] == "application/json"
    assert seen["body"] == {
        "model": "llama3.2",
        "messages": [{"role": "user", "content": _USER_CONTENT}],
    }
    assert "provider=ollama" in caplog.text
    assert "model=llama3.2" in caplog.text
    assert "latency_ms=" in caplog.text


@pytest.mark.parametrize(
    ("configured_base_url", "expected_url"),
    [
        (
            "http://ollama.internal:11434",
            "http://ollama.internal:11434/v1/chat/completions",
        ),
        (
            "http://ollama.internal:11434/",
            "http://ollama.internal:11434/v1/chat/completions",
        ),
    ],
)
async def test_ollama_honors_a_non_default_base_url(
    configured_base_url: str,
    expected_url: str,
) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("authorization")
        return _completion("ok")

    application = create_app(
        _settings(ollama_base_url=configured_base_url),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat",
            json={
                "provider": "ollama",
                "messages": [{"role": "user", "content": _USER_CONTENT}],
            },
        )

    assert response.status_code == 200
    assert seen["url"] == expected_url
    assert seen["authorization"] is None


async def test_ollama_request_model_overrides_the_configured_default() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content.decode())
        return _completion("ok")

    application = create_app(
        _settings(ollama_model="llama3.2"),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat",
            json={
                "provider": "ollama",
                "model": "mistral",
                "messages": [
                    {"role": "system", "content": "Be brief"},
                    {"role": "user", "content": _USER_CONTENT},
                    {"role": "assistant", "content": "Sure."},
                ],
            },
        )

    assert response.status_code == 200
    assert response.json()["model"] == "mistral"
    assert seen["body"] == {
        "model": "mistral",
        "messages": [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": _USER_CONTENT},
            {"role": "assistant", "content": "Sure."},
        ],
    }


async def test_ollama_connection_failure_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed", request=request)

    application = create_app(
        _settings(),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat",
            json={
                "provider": "ollama",
                "messages": [{"role": "user", "content": _USER_CONTENT}],
            },
        )

    assert response.status_code == 502
    assert response.json() == {
        "error": "provider_error",
        "message": "Provider request failed",
        "provider": "ollama",
    }
