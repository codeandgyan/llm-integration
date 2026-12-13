from typing import Protocol

from app.inference.models import CompletionRequest, CompletionResult


class LLMProvider(Protocol):
    """A chat provider. Implementations supply `name` and `complete`."""

    name: str

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        """Return the full assistant message for `request`."""
        ...
