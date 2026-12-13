from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.schemas import ErrorBody
from app.core.errors import ProviderError, ProviderNotConfigured, ProviderNotFound
from app.inference.service import ModelRequired


def _error_response(status_code: int, error: str, message: str, provider: str | None) -> JSONResponse:
    body = ErrorBody(error=error, message=message, provider=provider)
    return JSONResponse(status_code=status_code, content=body.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    """Map inference failures onto the public error contract."""

    @app.exception_handler(ProviderNotFound)
    async def provider_not_found(_request: Request, exc: ProviderNotFound) -> JSONResponse:
        return _error_response(404, "provider_not_found", str(exc), exc.provider)

    @app.exception_handler(ProviderNotConfigured)
    async def provider_not_configured(
        _request: Request, exc: ProviderNotConfigured
    ) -> JSONResponse:
        return _error_response(503, "provider_not_configured", str(exc), exc.provider)

    @app.exception_handler(ProviderError)
    async def provider_error(_request: Request, exc: ProviderError) -> JSONResponse:
        return _error_response(502, "provider_error", str(exc), exc.provider)

    @app.exception_handler(ModelRequired)
    async def model_required(_request: Request, exc: ModelRequired) -> JSONResponse:
        return _error_response(422, "model_required", str(exc), exc.provider)
