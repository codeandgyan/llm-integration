import logging
import re

_AUTH_HEADER = re.compile(r"(?i)\bauthorization\s*:\s*bearer\s+\S+")
_BEARER = re.compile(r"(?i)\bbearer\s+\S+")
_KEY_ASSIGNMENT = re.compile(
    r"(?i)(\b(?:api[_-]?key|groq_api_key|openrouter_api_key)\b\s*[=:]\s*[\"']?)([^\s\"']+)"
)

_configured = False
_HANDLER_NAME = "app"


def redact(text: str) -> str:
    """Remove API keys and Authorization headers from a log message."""
    text = _AUTH_HEADER.sub("Authorization: Bearer [REDACTED]", text)
    text = _BEARER.sub("Bearer [REDACTED]", text)
    return _KEY_ASSIGNMENT.sub(r"\1[REDACTED]", text)


class _RedactingFormatter(logging.Formatter):
    """Redact the rendered line, including traceback text, without changing record.args.

    Uvicorn's access formatter reads the original argument tuple. Clearing it
    makes that formatter crash, so redaction happens only on the text we emit.
    """

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def configure_logging(level: str) -> None:
    """Configure process logging once. Later calls only update the log level."""
    global _configured

    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    root = logging.getLogger()
    root.setLevel(numeric_level)
    if _configured:
        return

    handler = logging.StreamHandler()
    handler.name = _HANDLER_NAME
    handler.setFormatter(
        _RedactingFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root.addHandler(handler)

    # httpx and httpcore can emit request metadata. Keep them at WARNING so
    # Authorization headers are not written even when the app log level is DEBUG.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    _configured = True


def log_inference(*, provider: str, model: str, latency_ms: float) -> None:
    """Log one completion. The message names the provider, model, and latency only."""
    logging.getLogger("app.inference").info(
        "provider=%s model=%s latency_ms=%.2f",
        provider,
        model,
        latency_ms,
    )
