import json
from collections.abc import AsyncIterator, Mapping

import httpx

from app.core.errors import ProviderError
from app.inference.models import CompletionRequest, CompletionResult

_CHAT_COMPLETIONS_PATH = "/chat/completions"
_DONE = object()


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
    url = _chat_completions_url(base_url)
    payload = _chat_payload(request, stream=False)
    request_headers = _json_headers(headers)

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


async def stream_chat_completions(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    headers: Mapping[str, str],
    request: CompletionRequest,
    provider: str,
) -> AsyncIterator[str]:
    """POST `{base_url}/chat/completions` with `"stream": true` and yield text chunks.

    Callers supply the base URL and headers. Each upstream line
    `data: {"choices":[{"delta":{"content":"..."}}]}` yields that content.
    `data: [DONE]` ends the stream.
    """
    url = _chat_completions_url(base_url)
    payload = _chat_payload(request, stream=True)
    request_headers = _json_headers(headers)

    try:
        async with client.stream("POST", url, headers=request_headers, json=payload) as response:
            if not response.is_success:
                await response.aread()
                raise ProviderError(
                    f"Upstream returned HTTP {response.status_code}",
                    provider=provider,
                )
            async for line in response.aiter_lines():
                event = _stream_event(line, provider=provider)
                if event is _DONE:
                    return
                if isinstance(event, str):
                    yield event
    except ProviderError:
        raise
    except httpx.HTTPError as exc:
        raise ProviderError("Provider request failed", provider=provider) from exc


def _chat_completions_url(base_url: str) -> str:
    return base_url.rstrip("/") + _CHAT_COMPLETIONS_PATH


def _chat_payload(request: CompletionRequest, *, stream: bool) -> dict[str, object]:
    payload: dict[str, object] = {
        "model": request.model,
        "messages": [
            {"role": message.role, "content": message.content} for message in request.messages
        ],
    }
    if stream:
        payload["stream"] = True
    return payload


def _json_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {**headers, "Content-Type": "application/json"}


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


def _stream_event(line: str, *, provider: str) -> str | None | object:
    """Return a text chunk, `_DONE`, or None when the line carries no text."""
    stripped = line.strip()
    if not stripped or stripped.startswith(":"):
        return None
    if not stripped.startswith("data:"):
        return None
    data = stripped[5:].strip()
    if data == "[DONE]":
        return _DONE
    try:
        payload = json.loads(data)
    except ValueError as exc:
        raise ProviderError(
            "Upstream response was not a chat completion stream",
            provider=provider,
        ) from exc
    if not isinstance(payload, dict):
        raise ProviderError(
            "Upstream response was not a chat completion stream",
            provider=provider,
        )
    content = _delta_content(payload)
    if content is None:
        return None
    if not isinstance(content, str):
        raise ProviderError(
            "Upstream response was not a chat completion stream",
            provider=provider,
        )
    return content or None


def _delta_content(payload: dict[str, object]) -> object:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return None
    return delta.get("content")
