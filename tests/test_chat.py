from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings
from app.core.errors import ProviderError, ProviderNotConfigured
from app.inference.models import CompletionRequest, CompletionResult
from app.main import create_app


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


class FakeProvider:
    """In-memory provider registered directly on the app registry."""

    def __init__(
        self,
        name: str = "fake",
        content: str = "hello",
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.content = content
        self.error = error
        self.requests: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return CompletionResult(provider=self.name, model=request.model, content=self.content)


def _user_message(content: str = "Hi") -> dict[str, str]:
    return {"role": "user", "content": content}


async def test_providers_list_is_empty_until_one_is_registered() -> None:
    application = create_app(_settings())

    async with _running(application) as client:
        empty = await client.get("/v1/providers")
        application.state.registry.register(FakeProvider(name="ollama"))
        application.state.registry.register(FakeProvider(name="groq"))
        listed = await client.get("/v1/providers")

    assert empty.status_code == 200
    assert empty.json() == {"providers": []}
    assert listed.status_code == 200
    assert listed.json() == {"providers": ["groq", "ollama"]}


async def test_chat_returns_the_fake_provider_completion() -> None:
    application = create_app(_settings())
    fake = FakeProvider(content="pong")

    async with _running(application) as client:
        application.state.registry.register(fake)
        response = await client.post(
            "/v1/chat",
            json={
                "provider": "fake",
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "Be brief"},
                    _user_message("Ping"),
                ],
            },
        )

    assert response.status_code == 200
    assert response.json() == {"provider": "fake", "model": "test-model", "content": "pong"}
    assert [message.model_dump() for message in fake.requests[0].messages] == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Ping"},
    ]


async def test_chat_uses_the_configured_provider_and_model_when_omitted() -> None:
    application = create_app(_settings())
    fake = FakeProvider(name="groq")

    async with _running(application) as client:
        application.state.registry.register(fake)
        response = await client.post("/v1/chat", json={"messages": [_user_message()]})

    assert response.status_code == 200
    assert response.json() == {
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "content": "hello",
    }
    assert fake.requests[0].model == "llama-3.3-70b-versatile"


@pytest.mark.parametrize(
    ("provider_name", "expected_model"),
    [
        ("groq", "llama-3.3-70b-versatile"),
        ("ollama", "llama3.2"),
        ("openrouter", "openai/gpt-4o-mini"),
    ],
)
async def test_chat_uses_the_provider_default_model(provider_name: str, expected_model: str) -> None:
    application = create_app(_settings())
    fake = FakeProvider(name=provider_name)

    async with _running(application) as client:
        application.state.registry.register(fake)
        response = await client.post(
            "/v1/chat",
            json={"provider": provider_name, "messages": [_user_message()]},
        )

    assert response.status_code == 200
    assert response.json()["model"] == expected_model
    assert fake.requests[0].model == expected_model


async def test_chat_request_model_overrides_the_configured_default() -> None:
    application = create_app(_settings())
    fake = FakeProvider(name="groq")

    async with _running(application) as client:
        application.state.registry.register(fake)
        response = await client.post(
            "/v1/chat",
            json={"model": "custom-model", "messages": [_user_message()]},
        )

    assert response.status_code == 200
    assert response.json()["model"] == "custom-model"
    assert fake.requests[0].model == "custom-model"


async def test_chat_unknown_provider_returns_404() -> None:
    application = create_app(_settings())

    async with _running(application) as client:
        response = await client.post(
            "/v1/chat",
            json={"provider": "missing", "messages": [_user_message()]},
        )

    assert response.status_code == 404
    assert response.json() == {
        "error": "provider_not_found",
        "message": "Unknown provider: missing",
        "provider": "missing",
    }


async def test_chat_unconfigured_provider_returns_503() -> None:
    application = create_app(_settings())
    fake = FakeProvider(error=ProviderNotConfigured("fake"))

    async with _running(application) as client:
        application.state.registry.register(fake)
        response = await client.post(
            "/v1/chat",
            json={"provider": "fake", "model": "test-model", "messages": [_user_message()]},
        )

    assert response.status_code == 503
    assert response.json() == {
        "error": "provider_not_configured",
        "message": "Provider is not configured: fake",
        "provider": "fake",
    }
    assert fake.requests[0].model == "test-model"


async def test_chat_provider_failure_returns_502() -> None:
    application = create_app(_settings())
    fake = FakeProvider(error=ProviderError("Upstream returned HTTP 500", provider="fake"))

    async with _running(application) as client:
        application.state.registry.register(fake)
        response = await client.post(
            "/v1/chat",
            json={"provider": "fake", "model": "test-model", "messages": [_user_message()]},
        )

    assert response.status_code == 502
    assert response.json() == {
        "error": "provider_error",
        "message": "Upstream returned HTTP 500",
        "provider": "fake",
    }


async def test_chat_timeout_returns_502() -> None:
    application = create_app(_settings())
    fake = FakeProvider(error=TimeoutError("timed out"))

    async with _running(application) as client:
        application.state.registry.register(fake)
        response = await client.post(
            "/v1/chat",
            json={"provider": "fake", "model": "test-model", "messages": [_user_message()]},
        )

    assert response.status_code == 502
    assert response.json() == {
        "error": "provider_error",
        "message": "Provider request failed",
        "provider": "fake",
    }


async def test_chat_requires_a_model_for_a_provider_without_a_default() -> None:
    application = create_app(_settings())
    fake = FakeProvider()

    async with _running(application) as client:
        application.state.registry.register(fake)
        response = await client.post("/v1/chat", json={"provider": "fake", "messages": [_user_message()]})

    assert response.status_code == 422
    assert response.json() == {
        "error": "model_required",
        "message": "A model is required for provider 'fake'",
        "provider": "fake",
    }
    assert fake.requests == []


@pytest.mark.parametrize(
    "payload",
    [
        {"provider": "fake", "model": "test-model", "messages": []},
        {"provider": "fake", "model": "test-model", "messages": [{"role": "tool", "content": "Hi"}]},
        {"provider": "fake", "model": "test-model"},
        {"provider": "fake", "model": "test-model", "messages": [{"role": "user"}]},
        {"provider": "", "model": "test-model", "messages": [{"role": "user", "content": "Hi"}]},
        {"provider": "fake", "model": "", "messages": [{"role": "user", "content": "Hi"}]},
    ],
)
async def test_chat_rejects_invalid_requests(payload: dict[str, object]) -> None:
    application = create_app(_settings())
    fake = FakeProvider()

    async with _running(application) as client:
        application.state.registry.register(fake)
        response = await client.post("/v1/chat", json=payload)

    assert response.status_code == 422
    assert fake.requests == []


async def test_chat_logs_provider_model_and_latency(caplog: pytest.LogCaptureFixture) -> None:
    application = create_app(_settings())
    secret = "user-secret-phrase"

    async with _running(application) as client:
        application.state.registry.register(FakeProvider())
        with caplog.at_level("INFO", logger="app.inference"):
            response = await client.post(
                "/v1/chat",
                json={
                    "provider": "fake",
                    "model": "test-model",
                    "messages": [_user_message(secret)],
                },
            )

    assert response.status_code == 200
    assert "provider=fake" in caplog.text
    assert "model=test-model" in caplog.text
    assert "latency_ms=" in caplog.text
    assert secret not in caplog.text
    assert "authorization" not in caplog.text.lower()
