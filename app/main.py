from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.api.exception_handlers import register_exception_handlers
from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.http import create_http_client
from app.core.logging import configure_logging
from app.inference.registry import ProviderRegistry
from app.providers import register_providers


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Pass `settings` in tests to avoid the process environment, and `transport`
    to keep provider calls off the network.
    """
    resolved = settings if settings is not None else get_settings()
    configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = create_http_client(resolved, transport)
        app.state.settings = resolved
        app.state.http_client = client
        app.state.registry = ProviderRegistry()
        try:
            register_providers(app.state.registry, resolved, client)
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="LLM Integration", lifespan=lifespan)
    register_exception_handlers(app)
    app.include_router(router)
    return app


app = create_app()
