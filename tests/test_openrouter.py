import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings
from app.main import create_app

_USER_CONTENT = "Please briefly explain the importance of fast AI inference."
_API_KEY = "sk-or-test-key"


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "default_provider": "openrouter",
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


async def test_openrouter_is_registered_only_when_the_api_key_is_set() -> None:
    unconfigured = create_app(_settings(openrouter_api_key=""))
    configured = create_app(_settings(openrouter_api_key=_API_KEY))

    async with _running(unconfigured) as client:
        without_key = await client.get("/v1/providers")
    async with _running(configured) as client:
        with_key = await client.get("/v1/providers")

    assert without_key.status_code == 200
    assert without_key.json() == {"providers": ["ollama"]}
    assert with_key.status_code == 200
    assert with_key.json() == {"providers": ["ollama", "openrouter"]}


async def test_openrouter_chat_posts_the_chat_completions_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers["authorization"]
        seen["content_type"] = request.headers["content-type"]
        seen["referer"] = request.headers.get("http-referer")
        seen["title"] = request.headers.get("x-title")
        seen["body"] = json.loads(request.content.decode())
        return _completion("Fast inference keeps responses interactive.")

    application = create_app(
        _settings(openrouter_api_key=_API_KEY),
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
        "provider": "openrouter",
        "model": "openai/gpt-4o-mini",
        "content": "Fast inference keeps responses interactive.",
    }
    assert seen["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen["authorization"] == f"Bearer {_API_KEY}"
    assert seen["content_type"] == "application/json"
    assert seen["referer"] is None
    assert seen["title"] is None
    assert seen["body"] == {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": _USER_CONTENT}],
    }
    assert "provider=openrouter" in caplog.text
    assert "model=openai/gpt-4o-mini" in caplog.text
    assert "latency_ms=" in caplog.text
    assert _API_KEY not in caplog.text
    assert "authorization" not in caplog.text.lower()


@pytest.mark.parametrize(
    ("site_url", "app_name", "expected_referer", "expected_title"),
    [
        ("https://example.com", "LLM Integration", "https://example.com", "LLM Integration"),
        ("https://example.com", "", "https://example.com", None),
        ("", "LLM Integration", None, "LLM Integration"),
    ],
)
async def test_openrouter_sends_attribution_headers_when_configured(
    site_url: str,
    app_name: str,
    expected_referer: str | None,
    expected_title: str | None,
) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["authorization"] = request.headers["authorization"]
        seen["referer"] = request.headers.get("http-referer")
        seen["title"] = request.headers.get("x-title")
        return _completion("ok")

    application = create_app(
        _settings(
            openrouter_api_key=_API_KEY,
            openrouter_site_url=site_url,
            openrouter_app_name=app_name,
        ),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": _USER_CONTENT}]},
        )

    assert response.status_code == 200
    assert seen["authorization"] == f"Bearer {_API_KEY}"
    assert seen["referer"] == expected_referer
    assert seen["title"] == expected_title


@pytest.mark.parametrize(
    ("configured_base_url", "expected_url"),
    [
        (
            "https://openrouter.example/api/v1",
            "https://openrouter.example/api/v1/chat/completions",
        ),
        (
            "https://openrouter.example/api/v1/",
            "https://openrouter.example/api/v1/chat/completions",
        ),
    ],
)
async def test_openrouter_honors_a_non_default_base_url(
    configured_base_url: str,
    expected_url: str,
) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers["authorization"]
        return _completion("ok")

    application = create_app(
        _settings(openrouter_api_key=_API_KEY, openrouter_base_url=configured_base_url),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": _USER_CONTENT}]},
        )

    assert response.status_code == 200
    assert seen["url"] == expected_url
    assert seen["authorization"] == f"Bearer {_API_KEY}"


async def test_openrouter_request_model_overrides_the_configured_default() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content.decode())
        return _completion("ok")

    application = create_app(
        _settings(openrouter_api_key=_API_KEY, openrouter_model="openai/gpt-4o-mini"),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat",
            json={
                "model": "anthropic/claude-3.5-sonnet",
                "messages": [
                    {"role": "system", "content": "Be brief"},
                    {"role": "user", "content": _USER_CONTENT},
                    {"role": "assistant", "content": "Sure."},
                ],
            },
        )

    assert response.status_code == 200
    assert response.json()["model"] == "anthropic/claude-3.5-sonnet"
    assert seen["body"] == {
        "model": "anthropic/claude-3.5-sonnet",
        "messages": [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": _USER_CONTENT},
            {"role": "assistant", "content": "Sure."},
        ],
    }


async def test_openrouter_returns_503_when_the_api_key_is_absent() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"OpenRouter was called without an API key: {request.url}")

    application = create_app(
        _settings(openrouter_api_key=""),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        named = await client.post(
            "/v1/chat",
            json={
                "provider": "openrouter",
                "messages": [{"role": "user", "content": _USER_CONTENT}],
            },
        )
        default = await client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": _USER_CONTENT}]},
        )

    expected = {
        "error": "provider_not_configured",
        "message": "Provider is not configured: openrouter",
        "provider": "openrouter",
    }
    assert named.status_code == 503
    assert named.json() == expected
    assert default.status_code == 503
    assert default.json() == expected


async def test_openrouter_upstream_error_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    application = create_app(
        _settings(openrouter_api_key=_API_KEY),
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
        "provider": "openrouter",
    }
    assert _API_KEY not in response.text
