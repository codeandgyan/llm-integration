class ProviderError(Exception):
    """A provider failed while handling a request."""

    def __init__(self, message: str, *, provider: str | None = None) -> None:
        self.provider = provider
        super().__init__(message)


class ProviderNotFound(ProviderError):
    """The requested provider is not registered."""

    def __init__(self, provider: str) -> None:
        super().__init__(f"Unknown provider: {provider}", provider=provider)


class ProviderNotConfigured(ProviderError):
    """The provider is registered but missing credentials or other required config."""

    def __init__(self, provider: str) -> None:
        super().__init__(f"Provider is not configured: {provider}", provider=provider)
