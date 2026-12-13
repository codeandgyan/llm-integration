from fastapi import APIRouter, Depends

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
