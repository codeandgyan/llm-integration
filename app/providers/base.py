from collections.abc import AsyncIterator
from typing import Protocol

from app.inference.models import CompletionRequest, CompletionResult


class LLMProvider(Protocol):
    """A chat provider. Implementations supply `name`, `complete`, and `stream`."""

    name: str

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        """Return the full assistant message for `request`."""
        ...

    def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        """Yield assistant text chunks for `request`."""
        ...
