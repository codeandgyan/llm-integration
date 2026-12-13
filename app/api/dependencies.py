from fastapi import Request

from app.core.config import Settings
from app.inference.registry import ProviderRegistry
from app.inference.service import InferenceService


def get_registry(request: Request) -> ProviderRegistry:
    return request.app.state.registry


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_inference_service(request: Request) -> InferenceService:
    return InferenceService(
        registry=get_registry(request),
        settings=get_app_settings(request),
    )
