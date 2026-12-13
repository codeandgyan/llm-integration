import httpx

from app.core.config import Settings


def create_http_client(settings: Settings) -> httpx.AsyncClient:
    """Build the process-wide client. Callers own its lifecycle."""
    return httpx.AsyncClient(timeout=settings.http_timeout_seconds)
