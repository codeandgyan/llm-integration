from app.core.config import Settings


def test_settings_load_from_env(monkeypatch) -> None:
    monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "mistral")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.example/api/v1")
    monkeypatch.setenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
    monkeypatch.setenv("OPENROUTER_SITE_URL", "https://example.com")
    monkeypatch.setenv("OPENROUTER_APP_NAME", "llm-integration")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("HTTP_TIMEOUT_SECONDS", "12.5")

    settings = Settings(_env_file=None)

    assert settings.default_provider == "ollama"
    assert settings.groq_api_key == "gsk-test"
    assert settings.groq_model == "llama-3.1-8b-instant"
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_model == "mistral"
    assert settings.openrouter_api_key == "sk-or-test"
    assert settings.openrouter_base_url == "https://openrouter.example/api/v1"
    assert settings.openrouter_model == "meta-llama/llama-3.3-70b-instruct"
    assert settings.openrouter_site_url == "https://example.com"
    assert settings.openrouter_app_name == "llm-integration"
    assert settings.log_level == "DEBUG"
    assert settings.http_timeout_seconds == 12.5


def test_settings_defaults_when_env_is_empty(monkeypatch) -> None:
    for name in (
        "DEFAULT_PROVIDER",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "OPENROUTER_MODEL",
        "OPENROUTER_SITE_URL",
        "OPENROUTER_APP_NAME",
        "LOG_LEVEL",
        "HTTP_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.default_provider == "groq"
    assert settings.groq_api_key == ""
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter_api_key == ""
    assert settings.log_level == "INFO"
    assert settings.http_timeout_seconds == 60.0


def test_settings_load_from_dotenv_file(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DEFAULT_PROVIDER=openrouter\nHTTP_TIMEOUT_SECONDS=7\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("DEFAULT_PROVIDER", raising=False)
    monkeypatch.delenv("HTTP_TIMEOUT_SECONDS", raising=False)
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.default_provider == "openrouter"
    assert settings.http_timeout_seconds == 7
