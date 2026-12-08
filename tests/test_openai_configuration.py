"""Tests for request-scoped API configuration and minimal connection checks."""

from types import SimpleNamespace

import pytest

import app.services.llm_service as llm_module
import app.services.openai_configuration as config
from app.services.llm_service import MissingAPIKeyError


class FakeResponses:
    def __init__(self, response=None, error: Exception | None = None):
        self.response = response or SimpleNamespace(output_text="OK")
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class FakeOpenAI:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.responses = FakeResponses()


def test_session_api_key_takes_precedence_without_mutating_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    clients = []

    def make_client(api_key: str) -> FakeOpenAI:
        client = FakeOpenAI(api_key)
        clients.append(client)
        return client

    monkeypatch.setattr(llm_module, "OpenAI", make_client)

    service = config.create_request_llm_service("session-key", "gpt-6.2-sol")

    assert clients[0].api_key == "session-key"
    assert service.model == "gpt-6.2-sol"
    assert __import__("os").environ["OPENAI_API_KEY"] == "environment-key"


def test_environment_key_and_model_are_fallbacks(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    monkeypatch.setenv("OPENAI_MODEL", "environment-model")
    monkeypatch.setattr(config, "load_local_environment", lambda: False)
    clients = []
    monkeypatch.setattr(llm_module, "OpenAI", lambda api_key: clients.append(api_key) or FakeOpenAI(api_key))

    service = config.create_request_llm_service(None, None)

    assert clients == ["environment-key"]
    assert service.model == "environment-model"


def test_missing_fallback_key_raises_safe_error(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(config, "load_local_environment", lambda: False)
    monkeypatch.setattr(config, "resolve_model", lambda model: model or "gpt-6-luna")

    with pytest.raises(MissingAPIKeyError):
        config.create_request_llm_service(None, "gpt-6-luna")


def test_model_fallback_reads_env_file_without_loading_key_into_environment(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=secret-placeholder\nOPENAI_MODEL=dotenv-model\n", encoding="utf-8")
    monkeypatch.setattr(config, "DEFAULT_ENV_FILE", env_file)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "existing-process-key")

    assert config.resolve_model(None) == "dotenv-model"
    assert __import__("os").getenv("OPENAI_API_KEY") == "existing-process-key"


def test_test_connection_sends_minimal_responses_request(monkeypatch) -> None:
    clients = []

    def make_client(api_key: str) -> FakeOpenAI:
        client = FakeOpenAI(api_key)
        clients.append(client)
        return client

    monkeypatch.setattr(llm_module, "OpenAI", make_client)
    config.test_openai_connection("session-key", "gpt-6.2-sol")

    assert clients[0].responses.calls == [
        {
            "model": "gpt-6.2-sol",
            "input": config.CONNECTION_TEST_PROMPT,
            "max_output_tokens": config.CONNECTION_TEST_MAX_OUTPUT_TOKENS,
        }
    ]


def test_connection_failure_is_safely_reported(monkeypatch) -> None:
    class FailingService:
        def generate_response(self, prompt, max_output_tokens):
            raise ValueError("sensitive provider details")

    monkeypatch.setattr(config, "create_request_llm_service", lambda key, model: FailingService())

    with pytest.raises(config.ConnectionTestError) as captured:
        config.test_openai_connection("session-key", "gpt-6.2-sol")
    assert "sensitive provider details" not in str(captured.value)


def test_verified_model_menu_contains_current_text_models() -> None:
    assert "gpt-6.2-sol" in config.SUPPORTED_TEXT_MODELS
    assert "gpt-6-luna" in config.SUPPORTED_TEXT_MODELS
    assert all(model.startswith("gpt-") for model in config.SUPPORTED_TEXT_MODELS)
