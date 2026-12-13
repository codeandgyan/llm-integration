from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from app.core.config import Settings
from app.providers.groq import GroqProvider
from app.providers.ollama import OllamaProvider

if TYPE_CHECKING:
    from app.inference.registry import ProviderRegistry


def register_providers(
    registry: ProviderRegistry,
    settings: Settings,
    client: httpx.AsyncClient,
) -> None:
    """Register the providers this process can call.

    Groq is registered when `GROQ_API_KEY` is set. Without that key it is
    recorded as unconfigured, so a chat request names a known provider and
    returns 503 instead of an unknown-provider 404.

    Ollama needs no key. It is always registered, and its base URL comes from
    settings. Connection failures surface as provider errors.
    """
    if settings.groq_api_key:
        registry.register(GroqProvider(client=client, api_key=settings.groq_api_key))
    else:
        registry.mark_unconfigured(GroqProvider.name)

    registry.register(OllamaProvider(client=client, base_url=settings.ollama_base_url))
