"""Request-scoped OpenAI configuration helpers for the local Streamlit UI."""

import os
from dotenv import dotenv_values

from app.core.config import DEFAULT_ENV_FILE, load_local_environment
from app.services.llm_service import DEFAULT_MODEL, LLMError, LLMService

# These model IDs are listed in OpenAI's current model catalog and support text
# generation through the Responses API. Custom IDs can also be entered manually.
SUPPORTED_TEXT_MODELS = (
    "gpt-6.2-sol",
    "gpt-6-luna",
    "gpt-6.2-astra",
)
CONNECTION_TEST_PROMPT = "Reply only with OK."
CONNECTION_TEST_MAX_OUTPUT_TOKENS = 16


class ConnectionTestError(Exception):
    """Safe error for unexpected connection-test failures."""


def resolve_api_key(session_key: str | None) -> str | None:
    """Prefer an entered key; fall back to process or local environment config."""
    if session_key and session_key.strip():
        return session_key.strip()
    return os.getenv("OPENAI_API_KEY")


def resolve_model(selected_model: str | None) -> str:
    """Resolve a selected model with the existing environment/default fallback."""
    if selected_model:
        return selected_model
    environment_model = os.getenv("OPENAI_MODEL")
    if environment_model:
        return environment_model
    local_model = dotenv_values(DEFAULT_ENV_FILE).get("OPENAI_MODEL")
    return str(local_model) if local_model else DEFAULT_MODEL


def create_request_llm_service(
    session_key: str | None,
    selected_model: str | None,
) -> LLMService:
    """Create an uncached client/service for one UI action, without env mutation."""
    # Load the existing dotenv fallback only when no session key was entered.
    if not (session_key and session_key.strip()):
        load_local_environment()
    return LLMService(
        api_key=resolve_api_key(session_key),
        model=resolve_model(selected_model),
        load_environment=False,
    )


def test_openai_connection(session_key: str | None, selected_model: str | None) -> None:
    """Send a minimal Responses API request and raise only safe service errors."""
    try:
        service = create_request_llm_service(session_key, selected_model)
        service.generate_response(
            CONNECTION_TEST_PROMPT,
            max_output_tokens=CONNECTION_TEST_MAX_OUTPUT_TOKENS,
        )
    except LLMError:
        raise
    except Exception:
        raise ConnectionTestError(
            "The selected model could not be reached. Check the model ID and try again."
        ) from None
