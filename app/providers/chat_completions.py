from collections.abc import Mapping

import httpx

from app.core.errors import ProviderError
from app.inference.models import CompletionRequest, CompletionResult

_CHAT_COMPLETIONS_PATH = "/chat/completions"


async def post_chat_completions(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    headers: Mapping[str, str],
    request: CompletionRequest,
    provider: str,
) -> CompletionResult:
    """POST `{base_url}/chat/completions` and return the assistant text.

    Callers supply the base URL and headers. The JSON body is only `model`
    and `messages`, and the assistant text is `choices[0].message.content`.
    """
    url = base_url.rstrip("/") + _CHAT_COMPLETIONS_PATH
    payload = {
        "model": request.model,
        "messages": [
            {"role": message.role, "content": message.content} for message in request.messages
        ],
    }
    request_headers = {**headers, "Content-Type": "application/json"}

    try:
        response = await client.post(url, headers=request_headers, json=payload)
    except httpx.HTTPError as exc:
        raise ProviderError("Provider request failed", provider=provider) from exc

    if not response.is_success:
        raise ProviderError(
            f"Upstream returned HTTP {response.status_code}",
            provider=provider,
        )

    content = _message_content(response, provider=provider)
    return CompletionResult(provider=provider, model=request.model, content=content)


def _message_content(response: httpx.Response, *, provider: str) -> str:
    try:
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ProviderError(
            "Upstream response was not a chat completion",
            provider=provider,
        ) from exc
    if not isinstance(content, str):
        raise ProviderError(
            "Upstream response was not a chat completion",
            provider=provider,
        )
    return content
