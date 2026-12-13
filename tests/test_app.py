from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings
from app.core.errors import ProviderNotFound
from app.inference.registry import ProviderRegistry
from app.main import app as uvicorn_app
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


async def test_app_starts_and_health_returns_200() -> None:
    application = create_app(_settings())

    async with _running(application) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_uvicorn_entry_is_the_app_factory_result() -> None:
    assert isinstance(uvicorn_app, FastAPI)


async def test_lifespan_client_is_open_then_closed() -> None:
    application = create_app(_settings(http_timeout_seconds=5))

    async with _running(application) as client:
        await client.get("/health")
        shared_client = application.state.http_client
        assert isinstance(shared_client, httpx.AsyncClient)
        assert shared_client.is_closed is False
        assert shared_client.timeout == httpx.Timeout(5.0)

    assert application.state.http_client.is_closed is True


async def test_registry_registers_ollama_at_startup() -> None:
    application = create_app(_settings())

    async with _running(application) as client:
        await client.get("/health")
        registry = application.state.registry

    assert isinstance(registry, ProviderRegistry)
    assert registry.names() == ["ollama"]


def test_unknown_provider_raises_provider_not_found() -> None:
    registry = ProviderRegistry()

    with pytest.raises(ProviderNotFound, match="missing") as exc_info:
        registry.get("missing")

    assert exc_info.value.provider == "missing"
