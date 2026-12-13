from collections.abc import AsyncIterator

import httpx

from app.inference.models import CompletionRequest, CompletionResult
from app.providers.chat_completions import post_chat_completions, stream_chat_completions


class OllamaProvider:
    """Ollama chat completions at `{base_url}/v1`, with no auth header.

    `base_url` is the server root from settings, for example
    `http://localhost:11434`. The OpenAI-compatible API is under `/v1`.
    """

    name = "ollama"

    def __init__(self, *, client: httpx.AsyncClient, base_url: str) -> None:
        self._client = client
        self.base_url = f"{base_url.rstrip('/')}/v1"

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        return await post_chat_completions(
            self._client,
            base_url=self.base_url,
            headers={},
            request=request,
            provider=self.name,
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        async for chunk in stream_chat_completions(
            self._client,
            base_url=self.base_url,
            headers={},
            request=request,
            provider=self.name,
        ):
            yield chunk
