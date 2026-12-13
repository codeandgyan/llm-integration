import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Protocol

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings
from app.inference.models import CompletionRequest, Message
from app.main import create_app
from app.providers.groq import GroqProvider
from app.providers.ollama import OllamaProvider
from app.providers.openrouter import OpenRouterProvider

_USER_CONTENT = "Please briefly explain the importance of fast AI inference."
_GROQ_KEY = "gsk-test-key"
_OPENROUTER_KEY = "sk-or-test-key"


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


def _user_message(content: str = _USER_CONTENT) -> dict[str, str]:
    return {"role": "user", "content": content}


def _upstream_sse(chunks: list[str]) -> bytes:
    """OpenAI-style SSE: comments, role, text deltas, an empty delta, then [DONE]."""
    lines = [
        ": keep-alive\n",
        "\n",
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":""}}]}\n\n',
    ]
    for chunk in chunks:
        payload = json.dumps({"choices": [{"index": 0, "delta": {"content": chunk}}]})
        lines.append(f"data: {payload}\n\n")
    lines.append('data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def _frames(events: list[dict[str, object]]) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


@pytest.mark.parametrize(
    ("provider_name", "settings_overrides", "expected_url", "expected_model", "expected_auth"),
    [
        (
            "groq",
            {"groq_api_key": _GROQ_KEY},
            "https://api.groq.com/openai/v1/chat/completions",
            "llama-3.3-70b-versatile",
            f"Bearer {_GROQ_KEY}",
        ),
        (
            "ollama",
            {},
            "http://localhost:11434/v1/chat/completions",
            "llama3.2",
            None,
        ),
        (
            "openrouter",
            {"openrouter_api_key": _OPENROUTER_KEY},
            "https://openrouter.ai/api/v1/chat/completions",
            "openai/gpt-4o-mini",
            f"Bearer {_OPENROUTER_KEY}",
        ),
    ],
)
async def test_chat_stream_returns_sse_frames_from_the_upstream_stream(
    provider_name: str,
    settings_overrides: dict[str, object],
    expected_url: str,
    expected_model: str,
    expected_auth: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen: dict[str, object] = {}
    chunks = ["Fast ", 'say "hi"']

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("authorization")
        seen["content_type"] = request.headers["content-type"]
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(200, content=_upstream_sse(chunks))

    application = create_app(_settings(**settings_overrides), transport=httpx.MockTransport(handler))

    async with _running(application) as client:
        with caplog.at_level("INFO", logger="app.inference"):
            response = await client.post(
                "/v1/chat/stream",
                json={"provider": provider_name, "messages": [_user_message()]},
            )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == _frames(
        [
            {"content": "Fast "},
            {"content": 'say "hi"'},
            {"done": True},
        ]
    )
    assert seen["url"] == expected_url
    assert seen["authorization"] == expected_auth
    assert seen["content_type"] == "application/json"
    assert seen["body"] == {
        "model": expected_model,
        "messages": [_user_message()],
        "stream": True,
    }
    assert f"provider={provider_name}" in caplog.text
    assert f"model={expected_model}" in caplog.text
    assert "latency_ms=" in caplog.text
    assert _USER_CONTENT not in caplog.text
    assert "authorization" not in caplog.text.lower()
    if expected_auth is not None:
        assert expected_auth.removeprefix("Bearer ") not in caplog.text


async def test_chat_stream_emits_done_when_the_upstream_sends_no_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_upstream_sse([]))

    application = create_app(
        _settings(groq_api_key=_GROQ_KEY),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat/stream",
            json={"messages": [_user_message()]},
        )

    assert response.status_code == 200
    assert response.text == _frames([{"done": True}])


async def test_chat_stream_request_model_overrides_the_configured_default() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(200, content=_upstream_sse(["ok"]))

    application = create_app(
        _settings(groq_api_key=_GROQ_KEY),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat/stream",
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "system", "content": "Be brief"},
                    _user_message(),
                    {"role": "assistant", "content": "Sure."},
                ],
            },
        )

    assert response.status_code == 200
    assert seen["body"] == {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": "Be brief"},
            _user_message(),
            {"role": "assistant", "content": "Sure."},
        ],
        "stream": True,
    }


async def test_chat_stream_unknown_provider_returns_404() -> None:
    application = create_app(_settings())

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat/stream",
            json={"provider": "missing", "messages": [_user_message()]},
        )

    assert response.status_code == 404
    assert response.json() == {
        "error": "provider_not_found",
        "message": "Unknown provider: missing",
        "provider": "missing",
    }


@pytest.mark.parametrize(
    ("provider_name", "settings_overrides"),
    [
        ("groq", {}),
        ("openrouter", {"default_provider": "openrouter"}),
    ],
)
async def test_chat_stream_unconfigured_provider_returns_503(
    provider_name: str,
    settings_overrides: dict[str, object],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"{provider_name} was called without an API key: {request.url}")

    application = create_app(
        _settings(**settings_overrides),
        transport=httpx.MockTransport(handler),
    )
    expected = {
        "error": "provider_not_configured",
        "message": f"Provider is not configured: {provider_name}",
        "provider": provider_name,
    }

    async with _running(application) as client:
        named = await client.post(
            "/v1/chat/stream",
            json={"provider": provider_name, "messages": [_user_message()]},
        )
        default = await client.post("/v1/chat/stream", json={"messages": [_user_message()]})

    assert named.status_code == 503
    assert named.json() == expected
    assert default.status_code == 503
    assert default.json() == expected


async def test_chat_stream_upstream_error_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    application = create_app(
        _settings(groq_api_key=_GROQ_KEY),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post("/v1/chat/stream", json={"messages": [_user_message()]})

    assert response.status_code == 502
    assert response.json() == {
        "error": "provider_error",
        "message": "Upstream returned HTTP 401",
        "provider": "groq",
    }
    assert _GROQ_KEY not in response.text


async def test_chat_stream_connection_failure_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed", request=request)

    application = create_app(_settings(), transport=httpx.MockTransport(handler))

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat/stream",
            json={"provider": "ollama", "messages": [_user_message()]},
        )

    assert response.status_code == 502
    assert response.json() == {
        "error": "provider_error",
        "message": "Provider request failed",
        "provider": "ollama",
    }


class _NamedProvider:
    def __init__(self, name: str) -> None:
        self.name = name


async def test_chat_stream_requires_a_model_for_a_provider_without_a_default() -> None:
    application = create_app(_settings())

    async with _running(application) as client:
        application.state.registry.register(_NamedProvider("fake"))
        response = await client.post(
            "/v1/chat/stream",
            json={"provider": "fake", "messages": [_user_message()]},
        )

    assert response.status_code == 422
    assert response.json() == {
        "error": "model_required",
        "message": "A model is required for provider 'fake'",
        "provider": "fake",
    }


async def test_chat_stream_stops_at_the_upstream_done_marker() -> None:
    body = (
        'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
        "data: [DONE]\n\n"
        'data: {"choices":[{"delta":{"content":" ignored"}}]}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body.encode())

    application = create_app(
        _settings(groq_api_key=_GROQ_KEY),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post("/v1/chat/stream", json={"messages": [_user_message()]})

    assert response.status_code == 200
    assert response.text == _frames([{"content": "Hi"}, {"done": True}])


async def test_chat_stream_malformed_upstream_event_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"data: not-json\n\n")

    application = create_app(
        _settings(groq_api_key=_GROQ_KEY),
        transport=httpx.MockTransport(handler),
    )

    async with _running(application) as client:
        response = await client.post("/v1/chat/stream", json={"messages": [_user_message()]})

    assert response.status_code == 502
    assert response.json() == {
        "error": "provider_error",
        "message": "Upstream response was not a chat completion stream",
        "provider": "groq",
    }


async def test_chat_stream_rejects_an_empty_message_list() -> None:
    application = create_app(_settings(groq_api_key=_GROQ_KEY))

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat/stream",
            json={"messages": []},
        )

    assert response.status_code == 422


class _StreamingProvider(Protocol):
    def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        """Yield assistant text chunks."""


@pytest.mark.parametrize(
    ("provider_name", "build", "expected_base_url", "expected_headers"),
    [
        (
            "groq",
            lambda client: GroqProvider(client=client, api_key=_GROQ_KEY),
            "https://api.groq.com/openai/v1",
            {"Authorization": f"Bearer {_GROQ_KEY}"},
        ),
        (
            "ollama",
            lambda client: OllamaProvider(client=client, base_url="http://ollama.internal:11434/"),
            "http://ollama.internal:11434/v1",
            {},
        ),
        (
            "openrouter",
            lambda client: OpenRouterProvider(
                client=client,
                api_key=_OPENROUTER_KEY,
                base_url="https://openrouter.ai/api/v1/",
                site_url="https://example.com",
                app_name="LLM Integration",
            ),
            "https://openrouter.ai/api/v1",
            {
                "Authorization": f"Bearer {_OPENROUTER_KEY}",
                "HTTP-Referer": "https://example.com",
                "X-Title": "LLM Integration",
            },
        ),
    ],
)
async def test_providers_call_the_shared_stream_helper(
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    build: Callable[[httpx.AsyncClient], _StreamingProvider],
    expected_base_url: str,
    expected_headers: dict[str, str],
) -> None:
    calls: list[dict[str, object]] = []

    async def fake_stream(
        client: httpx.AsyncClient,
        *,
        base_url: str,
        headers: dict[str, str],
        request: CompletionRequest,
        provider: str,
    ) -> AsyncIterator[str]:
        calls.append(
            {
                "client": client,
                "base_url": base_url,
                "headers": dict(headers),
                "model": request.model,
                "messages": [message.model_dump() for message in request.messages],
                "provider": provider,
            }
        )
        yield "Hello"
        yield " world"

    monkeypatch.setattr(f"app.providers.{provider_name}.stream_chat_completions", fake_stream)
    message = Message(role="user", content="Hi")
    request = CompletionRequest(model="custom-model", messages=[message])

    async with httpx.AsyncClient() as client:
        provider = build(client)
        chunks = [chunk async for chunk in provider.stream(request)]

    assert chunks == ["Hello", " world"]
    assert calls == [
        {
            "client": client,
            "base_url": expected_base_url,
            "headers": expected_headers,
            "model": "custom-model",
            "messages": [{"role": "user", "content": "Hi"}],
            "provider": provider_name,
        }
    ]
