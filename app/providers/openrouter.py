from collections.abc import AsyncIterator

import httpx

from app.core.errors import ProviderNotConfigured
from app.inference.models import CompletionRequest, CompletionResult
from app.providers.chat_completions import post_chat_completions, stream_chat_completions


class OpenRouterProvider:
    """OpenRouter chat completions: bearer token and optional attribution headers.

    `HTTP-Referer` is sent when a site URL is set, and `X-Title` when an app
    name is set. OpenRouter uses those headers for app rankings.
    """

    name = "openrouter"

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        api_key: str,
        base_url: str,
        site_url: str = "",
        app_name: str = "",
    ) -> None:
        self._client = client
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._site_url = site_url
        self._app_name = app_name

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        self._ensure_configured()
        return await post_chat_completions(
            self._client,
            base_url=self.base_url,
            headers=self._headers(),
            request=request,
            provider=self.name,
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        self._ensure_configured()
        async for chunk in stream_chat_completions(
            self._client,
            base_url=self.base_url,
            headers=self._headers(),
            request=request,
            provider=self.name,
        ):
            yield chunk

    def _ensure_configured(self) -> None:
        if not self._api_key:
            raise ProviderNotConfigured(self.name)

    def _headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if self._site_url:
            headers["HTTP-Referer"] = self._site_url
        if self._app_name:
            headers["X-Title"] = self._app_name
        return headers
