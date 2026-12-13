import time

from app.core.config import Settings
from app.core.errors import ProviderError
from app.core.logging import log_inference
from app.inference.models import CompletionRequest, CompletionResult, Message
from app.inference.registry import ProviderRegistry


class ModelRequired(Exception):
    """The request omitted `model` and this provider has no configured default."""

    def __init__(self, provider: str) -> None:
        self.provider = provider
        super().__init__(f"A model is required for provider '{provider}'")


class InferenceService:
    """Pick a provider, apply config defaults, and call `complete`.

    `ProviderError` subclasses propagate unchanged. Any other failure from the
    provider, including timeouts and unexpected upstream errors, is raised as
    `ProviderError` so the API can return 502.
    """

    def __init__(self, registry: ProviderRegistry, settings: Settings) -> None:
        self._registry = registry
        self._settings = settings

    async def complete(
        self,
        *,
        provider: str | None,
        model: str | None,
        messages: list[Message],
    ) -> CompletionResult:
        provider_name = provider or self._settings.default_provider
        llm = self._registry.get(provider_name)
        resolved_model = model or self._default_model(provider_name)
        request = CompletionRequest(model=resolved_model, messages=messages)

        started = time.perf_counter()
        try:
            result = await llm.complete(request)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("Provider request failed", provider=provider_name) from exc
        else:
            return result
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            log_inference(provider=provider_name, model=resolved_model, latency_ms=latency_ms)

    def _default_model(self, provider_name: str) -> str:
        defaults = {
            "groq": self._settings.groq_model,
            "ollama": self._settings.ollama_model,
            "openrouter": self._settings.openrouter_model,
        }
        configured = defaults.get(provider_name, "")
        if not configured:
            raise ModelRequired(provider_name)
        return configured
