from app.core.errors import ProviderNotConfigured, ProviderNotFound
from app.providers.base import LLMProvider


class ProviderRegistry:
    """In-memory map of provider name to provider. Starts empty.

    `names` lists providers that were registered. A known provider that is
    missing credentials can be marked unconfigured so `get` raises
    `ProviderNotConfigured` without appearing in that list.
    """

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}
        self._unconfigured: set[str] = set()

    def register(self, provider: LLMProvider) -> None:
        self._unconfigured.discard(provider.name)
        self._providers[provider.name] = provider

    def mark_unconfigured(self, name: str) -> None:
        """Remember a known provider that cannot run until it is configured."""
        if name not in self._providers:
            self._unconfigured.add(name)

    def get(self, name: str) -> LLMProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            if name in self._unconfigured:
                raise ProviderNotConfigured(name) from exc
            raise ProviderNotFound(name) from exc

    def names(self) -> list[str]:
        return sorted(self._providers)
