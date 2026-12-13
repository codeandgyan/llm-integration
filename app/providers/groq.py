import httpx

from app.core.errors import ProviderNotConfigured
from app.inference.models import CompletionRequest, CompletionResult
from app.providers.chat_completions import post_chat_completions


class GroqProvider:
    """Groq chat completions: JSON body, bearer token, shared HTTP client."""

    name = "groq"
    base_url = "https://api.groq.com/openai/v1"

    def __init__(self, *, client: httpx.AsyncClient, api_key: str) -> None:
        self._client = client
        self._api_key = api_key

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        if not self._api_key:
            raise ProviderNotConfigured(self.name)
        return await post_chat_completions(
            self._client,
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            request=request,
            provider=self.name,
        )
