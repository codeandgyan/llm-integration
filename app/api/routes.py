import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_inference_service, get_registry
from app.api.schemas import ChatRequest, ChatResponse, ProviderListResponse
from app.inference.registry import ProviderRegistry
from app.inference.service import InferenceService

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/v1/providers", response_model=ProviderListResponse)
async def list_providers(
    registry: ProviderRegistry = Depends(get_registry),
) -> ProviderListResponse:
    return ProviderListResponse(providers=registry.names())


@router.post("/v1/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    service: InferenceService = Depends(get_inference_service),
) -> ChatResponse:
    result = await service.complete(
        provider=body.provider,
        model=body.model,
        messages=body.messages,
    )
    return ChatResponse(provider=result.provider, model=result.model, content=result.content)


@router.post("/v1/chat/stream")
async def chat_stream(
    body: ChatRequest,
    service: InferenceService = Depends(get_inference_service),
) -> StreamingResponse:
    chunks = await service.stream(
        provider=body.provider,
        model=body.model,
        messages=body.messages,
    )
    return StreamingResponse(
        _server_sent_events(chunks),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


async def _server_sent_events(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """One `data: {"content": ...}` event per chunk, then `data: {"done": true}`."""
    async for chunk in chunks:
        yield f"data: {json.dumps({'content': chunk})}\n\n"
    yield f"data: {json.dumps({'done': True})}\n\n"
