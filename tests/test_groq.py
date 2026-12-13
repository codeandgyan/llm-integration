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


async def test_groq_is_registered_only_when_the_api_key_is_set() -> None:
    unconfigured = create_app(_settings(groq_api_key=""))
    configured = create_app(_settings(groq_api_key="gsk-test-key"))

    async with _running(unconfigured) as client:
        without_key = await client.get("/v1/providers")
    async with _running(configured) as client:
        with_key = await client.get("/v1/providers")

    assert without_key.status_code == 200
    assert without_key.json() == {"providers": ["ollama"]}
    assert with_key.status_code == 200
    assert with_key.json() == {"providers": ["groq", "ollama"]}


async def test_groq_chat_posts_the_chat_completions_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers["authorization"]
        seen["content_type"] = request.headers["content-type"]
        seen["body"] = json.loads(request.content.decode())
        return _completion("Fast inference keeps responses interactive.")

    application = create_app(
        _settings(groq_api_key="gsk-test-key"),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        with caplog.at_level("INFO", logger="app.inference"):
            response = await client.post(
                "/v1/chat",
                json={"messages": [{"role": "user", "content": _USER_CONTENT}]},
            )

    assert response.status_code == 200
    assert response.json() == {
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "content": "Fast inference keeps responses interactive.",
    }
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["authorization"] == "Bearer gsk-test-key"
    assert seen["content_type"] == "application/json"
    assert seen["body"] == {
        "model": "llama-3.3-70b-versatile",
        "messages": [{"role": "user", "content": _USER_CONTENT}],
    }
    assert "provider=groq" in caplog.text
    assert "model=llama-3.3-70b-versatile" in caplog.text
    assert "latency_ms=" in caplog.text
    assert "gsk-test-key" not in caplog.text
    assert "authorization" not in caplog.text.lower()


async def test_groq_request_model_overrides_the_configured_default() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content.decode())
        return _completion("ok")

    application = create_app(
        _settings(groq_api_key="gsk-test-key", groq_model="llama-3.3-70b-versatile"),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat",
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "system", "content": "Be brief"},
                    {"role": "user", "content": _USER_CONTENT},
                    {"role": "assistant", "content": "Sure."},
                ],
            },
        )

    assert response.status_code == 200
    assert response.json()["model"] == "llama-3.1-8b-instant"
    assert seen["body"] == {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": _USER_CONTENT},
            {"role": "assistant", "content": "Sure."},
        ],
    }


async def test_groq_returns_503_when_the_api_key_is_absent() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Groq was called without an API key: {request.url}")

    application = create_app(
        _settings(groq_api_key=""),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        named = await client.post(
            "/v1/chat",
            json={"provider": "groq", "messages": [{"role": "user", "content": _USER_CONTENT}]},
        )
        default = await client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": _USER_CONTENT}]},
        )

    expected = {
        "error": "provider_not_configured",
        "message": "Provider is not configured: groq",
        "provider": "groq",
    }
    assert named.status_code == 503
    assert named.json() == expected
    assert default.status_code == 503
    assert default.json() == expected


async def test_groq_upstream_error_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    application = create_app(
        _settings(groq_api_key="gsk-test-key"),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": _USER_CONTENT}]},
        )

    assert response.status_code == 502
    assert response.json() == {
        "error": "provider_error",
        "message": "Upstream returned HTTP 401",
        "provider": "groq",
    }
    assert "gsk-test-key" not in response.text
