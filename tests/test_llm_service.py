"""Mocked tests for the OpenAI Responses API service; no paid calls are made."""

from types import SimpleNamespace
import os

import httpx2
import pytest
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

import app.services.llm_service as llm_service_module
from app.services.llm_service import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MODEL,
    EmptyModelResponseError,
    EmptyPromptError,
    LLMAPIError,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMService,
    MissingAPIKeyError,
)


class FakeResponses:
    """Capture Responses API parameters and return or raise a configured value."""

    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


class FakeClient:
    def __init__(self, responses: FakeResponses) -> None:
        self.responses = responses


def make_openai_error(error_type, status_code: int = 500):
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    if error_type in (AuthenticationError, RateLimitError):
        response = httpx2.Response(status_code, request=request)
        return error_type("sensitive diagnostic detail", response=response, body={"secret": "hidden"})
    if error_type in (APIConnectionError,):
        return error_type(message="sensitive connection detail", request=request)
    if error_type is APITimeoutError:
        return error_type(request=request)
    return error_type("sensitive API detail", request=request, body={"secret": "hidden"})


def test_successful_response_returns_output_text() -> None:
    responses = FakeResponses(result=SimpleNamespace(output_text="Generated answer."))
    service = LLMService(client=FakeClient(responses))

    result = service.generate_response("Explain this paper.")

    assert result == "Generated answer."


def test_correct_prompt_is_passed_to_responses_api() -> None:
    responses = FakeResponses(result=SimpleNamespace(output_text="Answer"))
    service = LLMService(client=FakeClient(responses))

    service.generate_response("Keep this prompt unchanged. ")

    assert responses.calls[0]["input"] == "Keep this prompt unchanged. "


def test_instructions_are_forwarded_to_responses_api() -> None:
    responses = FakeResponses(result=SimpleNamespace(output_text="Answer"))
    service = LLMService(client=FakeClient(responses))

    service.generate_response("Prompt", instructions="Use only supplied evidence.")

    assert responses.calls[0]["instructions"] == "Use only supplied evidence."


def test_configured_model_and_output_token_limit_are_used(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test-model")
    monkeypatch.setenv("OPENAI_MAX_OUTPUT_TOKENS", "321")
    responses = FakeResponses(result=SimpleNamespace(output_text="Answer"))
    service = LLMService(client=FakeClient(responses))

    service.generate_response("Prompt")

    assert service.model == "gpt-test-model"
    assert service.max_output_tokens == 321
    assert responses.calls[0] == {
        "model": "gpt-test-model",
        "input": "Prompt",
        "max_output_tokens": 321,
    }


def test_defaults_and_per_call_token_override(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MAX_OUTPUT_TOKENS", raising=False)
    responses = FakeResponses(result=SimpleNamespace(output_text="Answer"))
    service = LLMService(client=FakeClient(responses))

    service.generate_response("Prompt", max_output_tokens=55)

    assert service.model == DEFAULT_MODEL
    assert service.max_output_tokens == DEFAULT_MAX_OUTPUT_TOKENS
    assert responses.calls[0]["max_output_tokens"] == 55


@pytest.mark.parametrize("prompt", ["", "   ", "\n\t"])
def test_empty_prompt_is_rejected(prompt: str) -> None:
    responses = FakeResponses(result=SimpleNamespace(output_text="unused"))
    service = LLMService(client=FakeClient(responses))

    with pytest.raises(EmptyPromptError):
        service.generate_response(prompt)
    assert responses.calls == []


def test_missing_api_key_is_reported_without_exposing_a_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        LLMService()


def test_dotenv_values_load_before_openai_client_initialization(monkeypatch, tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=dotenv-test-key\n"
        "OPENAI_MODEL=dotenv-model\n"
        "OPENAI_MAX_OUTPUT_TOKENS=444\n",
        encoding="utf-8",
    )
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_MAX_OUTPUT_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    observed: dict[str, object] = {}

    def fake_openai_client(*, api_key: str) -> FakeClient:
        observed["key_loaded_before_client"] = api_key == "dotenv-test-key"
        observed["model_loaded_before_client"] = os.getenv("OPENAI_MODEL") == "dotenv-model"
        return FakeClient(FakeResponses(result=SimpleNamespace(output_text="ok")))

    monkeypatch.setattr(llm_service_module, "OpenAI", fake_openai_client)

    service = LLMService(env_file=env_file)

    assert observed == {
        "key_loaded_before_client": True,
        "model_loaded_before_client": True,
    }
    assert service.model == "dotenv-model"
    assert service.max_output_tokens == 444


def test_process_environment_values_take_precedence_over_dotenv(monkeypatch, tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=dotenv-key\n"
        "OPENAI_MODEL=dotenv-model\n"
        "OPENAI_MAX_OUTPUT_TOKENS=222\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "deployment-key")
    monkeypatch.setenv("OPENAI_MODEL", "deployment-model")
    monkeypatch.setenv("OPENAI_MAX_OUTPUT_TOKENS", "888")
    service = LLMService(client=FakeClient(FakeResponses()), env_file=env_file)

    assert service.model == "deployment-model"
    assert service.max_output_tokens == 888
    assert os.getenv("OPENAI_API_KEY") == "deployment-key"
    assert os.getenv("OPENAI_MODEL") == "deployment-model"
    assert os.getenv("OPENAI_MAX_OUTPUT_TOKENS") == "888"


def test_authentication_error_is_sanitized() -> None:
    error = make_openai_error(AuthenticationError, 401)
    service = LLMService(client=FakeClient(FakeResponses(error=error)))

    with pytest.raises(LLMAuthenticationError) as captured:
        service.generate_response("Prompt")
    assert "sensitive" not in str(captured.value)
    assert "hidden" not in str(captured.value)


def test_rate_limit_error_is_sanitized() -> None:
    error = make_openai_error(RateLimitError, 429)
    service = LLMService(client=FakeClient(FakeResponses(error=error)))

    with pytest.raises(LLMRateLimitError) as captured:
        service.generate_response("Prompt")
    assert "sensitive" not in str(captured.value)


@pytest.mark.parametrize("error_type", [APIConnectionError, APITimeoutError])
def test_connection_and_timeout_errors_are_sanitized(error_type) -> None:
    service = LLMService(client=FakeClient(FakeResponses(error=make_openai_error(error_type))))

    with pytest.raises(LLMConnectionError) as captured:
        service.generate_response("Prompt")
    assert "sensitive" not in str(captured.value)


def test_other_openai_api_error_is_sanitized() -> None:
    service = LLMService(client=FakeClient(FakeResponses(error=make_openai_error(APIError))))

    with pytest.raises(LLMAPIError) as captured:
        service.generate_response("Prompt")
    assert "sensitive" not in str(captured.value)


@pytest.mark.parametrize("response", [None, SimpleNamespace(output_text=""), SimpleNamespace(output_text=" \n")])
def test_empty_or_unexpected_response_is_rejected(response) -> None:
    service = LLMService(client=FakeClient(FakeResponses(result=response)))

    with pytest.raises(EmptyModelResponseError):
        service.generate_response("Prompt")
