import time
from collections.abc import AsyncIterator

from app.core.config import Settings
from app.core.errors import ProviderError
from app.core.logging import log_inference
from app.inference.models import CompletionRequest, CompletionResult, Message
from app.inference.registry import ProviderRegistry
from app.providers.base import LLMProvider


class ModelRequired(Exception):
    """The request omitted `model` and this provider has no configured default."""

    def __init__(self, provider: str) -> None:
        self.provider = provider
        super().__init__(f"A model is required for provider '{provider}'")


class InferenceService:
    """Pick a provider, apply config defaults, and call `complete` or `stream`.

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
        provider_name, llm, request = self._prepare(
            provider=provider,
            model=model,
            messages=messages,
        )
        started = time.perf_counter()
        try:
            return await llm.complete(request)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("Provider request failed", provider=provider_name) from exc
        finally:
            self._log(provider_name, request.model, started)

    async def stream(
        self,
        *,
        provider: str | None,
        model: str | None,
        messages: list[Message],
    ) -> AsyncIterator[str]:
        """Return text chunks for one chat.

        The first chunk is pulled before this returns so an upstream failure
        is still a JSON error. The SSE response starts only after that succeeds.
        """
        provider_name, llm, request = self._prepare(
            provider=provider,
            model=model,
            messages=messages,
        )
        upstream = llm.stream(request)
        started = time.perf_counter()
        try:
            first = await anext(upstream)
        except StopAsyncIteration:
            self._log(provider_name, request.model, started)
            return _no_chunks()
        except ProviderError:
            await upstream.aclose()
            self._log(provider_name, request.model, started)
            raise
        except Exception as exc:
            await upstream.aclose()
            self._log(provider_name, request.model, started)
            raise ProviderError("Provider request failed", provider=provider_name) from exc

        async def chunks() -> AsyncIterator[str]:
            try:
                yield first
                async for chunk in upstream:
                    yield chunk
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError("Provider request failed", provider=provider_name) from exc
            finally:
                await upstream.aclose()
                self._log(provider_name, request.model, started)

        return chunks()

    def _prepare(
        self,
        *,
        provider: str | None,
        model: str | None,
        messages: list[Message],
    ) -> tuple[str, LLMProvider, CompletionRequest]:
        provider_name = provider or self._settings.default_provider
        llm = self._registry.get(provider_name)
        resolved_model = model or self._default_model(provider_name)
        return provider_name, llm, CompletionRequest(model=resolved_model, messages=messages)

    def _log(self, provider: str, model: str, started: float) -> None:
        log_inference(
            provider=provider,
            model=model,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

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


async def _no_chunks() -> AsyncIterator[str]:
    """Yield nothing. The API still emits the terminal done event."""
    for chunk in ():
        yield chunk
