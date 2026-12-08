"""Reusable text generation service backed by the OpenAI Responses API."""

from __future__ import annotations

import os
from typing import Any, Protocol

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

from app.core.config import load_local_environment

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_MAX_OUTPUT_TOKENS = 1000


class ResponsesClient(Protocol):
    """The subset of the OpenAI client used by this service."""

    responses: Any


class LLMError(Exception):
    """Base class for safe, user-facing language-model errors."""


class MissingAPIKeyError(LLMError):
    """Raised when OPENAI_API_KEY is not configured."""


class EmptyPromptError(LLMError):
    """Raised when a prompt contains no non-whitespace text."""


class LLMAuthenticationError(LLMError):
    """Raised when OpenAI rejects the configured credentials."""


class LLMRateLimitError(LLMError):
    """Raised when an OpenAI request exceeds its rate limit."""


class LLMConnectionError(LLMError):
    """Raised when the OpenAI API cannot be reached or times out."""


class LLMAPIError(LLMError):
    """Raised for other OpenAI SDK/API failures."""


class EmptyModelResponseError(LLMError):
    """Raised when a response has no usable generated text."""


class LLMService:
    """Generate text using one reusable OpenAI client instance.

    Configuration is read from ``OPENAI_API_KEY``, ``OPENAI_MODEL``, and
    ``OPENAI_MAX_OUTPUT_TOKENS``. A client may be injected for testing.
    """

    def __init__(
        self,
        client: ResponsesClient | None = None,
        model: str | None = None,
        max_output_tokens: int | None = None,
        env_file: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        load_environment: bool = True,
    ) -> None:
        if load_environment:
            load_local_environment(env_file)
        self.model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        if max_output_tokens is None:
            max_output_tokens = self._configured_max_output_tokens()
        self._validate_max_output_tokens(max_output_tokens)
        self.max_output_tokens = max_output_tokens

        if client is None:
            effective_api_key = api_key if api_key and api_key.strip() else os.getenv("OPENAI_API_KEY")
            if not effective_api_key or not effective_api_key.strip():
                raise MissingAPIKeyError("OPENAI_API_KEY is not configured.")
            client = OpenAI(api_key=effective_api_key)
        self.client = client

    @staticmethod
    def _configured_max_output_tokens() -> int:
        """Read and validate the output-token setting from the environment."""
        raw_value = os.getenv("OPENAI_MAX_OUTPUT_TOKENS", str(DEFAULT_MAX_OUTPUT_TOKENS))
        try:
            value = int(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("OPENAI_MAX_OUTPUT_TOKENS must be a positive integer.") from exc
        LLMService._validate_max_output_tokens(value)
        return value

    @staticmethod
    def _validate_max_output_tokens(value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("max_output_tokens must be a positive integer.")

    def generate_response(
        self,
        prompt: str,
        max_output_tokens: int | None = None,
        instructions: str | None = None,
    ) -> str:
        """Generate and return text for a non-empty user prompt."""
        if not prompt or not prompt.strip():
            raise EmptyPromptError("Prompt must not be empty or whitespace-only.")

        token_limit = self.max_output_tokens if max_output_tokens is None else max_output_tokens
        self._validate_max_output_tokens(token_limit)

        try:
            request: dict[str, object] = {
                "model": self.model,
                "input": prompt,
                "max_output_tokens": token_limit,
            }
            if instructions is not None:
                request["instructions"] = instructions
            response = self.client.responses.create(**request)
        except AuthenticationError:
            raise LLMAuthenticationError("OpenAI authentication failed. Check OPENAI_API_KEY.") from None
        except RateLimitError:
            raise LLMRateLimitError("OpenAI rate limit exceeded. Try again later.") from None
        except (APITimeoutError, APIConnectionError):
            raise LLMConnectionError("Could not connect to the OpenAI API or the request timed out.") from None
        except APIError:
            raise LLMAPIError("The OpenAI API returned an error.") from None
        except OpenAIError:
            raise LLMAPIError("The OpenAI SDK could not complete the request.") from None

        generated_text = getattr(response, "output_text", None)
        if not isinstance(generated_text, str) or not generated_text.strip():
            raise EmptyModelResponseError("The OpenAI response did not contain generated text.")
        return generated_text
