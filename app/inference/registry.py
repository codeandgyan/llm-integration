from app.core.errors import ProviderNotFound
from app.providers.base import LLMProvider


class ProviderRegistry:
    """In-memory map of provider name to provider. Starts empty."""

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}

    def register(self, provider: LLMProvider) -> None:
        self._providers[provider.name] = provider

    def get(self, name: str) -> LLMProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise ProviderNotFound(name) from exc

    def names(self) -> list[str]:
        return sorted(self._providers)
