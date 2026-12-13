import httpx

from app.core.config import Settings


def create_http_client(
    settings: Settings,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Build the process-wide client. Callers own its lifecycle.

    Certificate verification is disabled. Pass `transport` in tests so requests
    stay on `httpx.MockTransport`.
    """
    return httpx.AsyncClient(
        timeout=settings.http_timeout_seconds,
        transport=transport,
        verify=False,
    )
