from pydantic import BaseModel, Field

from app.inference.models import Message


class ChatRequest(BaseModel):
    """Chat completion request. Omitted provider or model fall back to settings."""

    provider: str | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1)
    messages: list[Message] = Field(min_length=1)


class ChatResponse(BaseModel):
    provider: str
    model: str
    content: str


class ProviderListResponse(BaseModel):
    providers: list[str]


class ErrorBody(BaseModel):
    """Stable JSON body for provider failures."""

    error: str
    message: str
    provider: str | None = None
