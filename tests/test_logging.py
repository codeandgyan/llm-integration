import logging

from app.core.logging import configure_logging, log_inference, redact


def test_redact_strips_authorization_and_api_keys() -> None:
    text = (
        "Authorization: Bearer sk-live-secret "
        "groq_api_key=gsk-secret-key "
        "api_key: 'another-secret'"
    )

    redacted = redact(text)

    assert "sk-live-secret" not in redacted
    assert "gsk-secret-key" not in redacted
    assert "another-secret" not in redacted
    assert "Authorization: Bearer [REDACTED]" in redacted
    assert "groq_api_key=[REDACTED]" in redacted


def _app_handler() -> logging.Handler:
    configure_logging("INFO")
    return next(handler for handler in logging.getLogger().handlers if handler.name == "app")


def test_configured_handler_redacts_secrets_without_clearing_args() -> None:
    handler = _app_handler()
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Authorization: Bearer %s openrouter_api_key=%s",
        args=("sk-live-secret", "sk-or-secret"),
        exc_info=None,
    )

    rendered = handler.format(record)

    assert "sk-live-secret" not in rendered
    assert "sk-or-secret" not in rendered
    assert "Authorization: Bearer [REDACTED]" in rendered
    assert record.args == ("sk-live-secret", "sk-or-secret")


def test_logging_preserves_structured_access_args() -> None:
    configure_logging("INFO")
    logger = logging.getLogger("app.test.access")
    captured: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record)

    handler = Capture()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        logger.info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:1234",
            "GET",
            "/health",
            "1.1",
            200,
        )
    finally:
        logger.removeHandler(handler)

    client_addr, method, full_path, http_version, status_code = captured[0].args
    assert (client_addr, method, full_path, http_version, status_code) == (
        "127.0.0.1:1234",
        "GET",
        "/health",
        "1.1",
        200,
    )


def test_configure_logging_runs_once() -> None:
    configure_logging("INFO")
    root = logging.getLogger()
    handler_count = len(root.handlers)

    configure_logging("DEBUG")

    assert len(root.handlers) == handler_count
    assert root.level == logging.DEBUG


def test_inference_log_includes_provider_model_and_latency(caplog) -> None:
    configure_logging("INFO")

    with caplog.at_level(logging.INFO, logger="app.inference"):
        log_inference(provider="groq", model="llama-3.3-70b-versatile", latency_ms=12.5)

    assert "provider=groq" in caplog.text
    assert "model=llama-3.3-70b-versatile" in caplog.text
    assert "latency_ms=12.50" in caplog.text
    assert "authorization" not in caplog.text.lower()
