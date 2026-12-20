"""Provider-neutral access to generative models.

Every provider implements the same small contract: `generate_json(prompt, schema, system_instruction)`
returns an instance of a Pydantic model (structured output). The rest of the application never depends
on a specific vendor SDK. Providers: Ollama (local), Mistral AI and Google Gemini (hosted APIs).
"""

from __future__ import annotations

import threading
from typing import Protocol, TypeVar

from pydantic import BaseModel

from backend.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when the LLM call fails or returns an unusable response."""


class LLMClient(Protocol):
    provider: str
    model_name: str

    def generate_json(self, prompt: str, schema: type[T], system_instruction: str) -> T: ...


def llm_label(client: LLMClient) -> str:
    """Engine label shown to users and stored with results, e.g. 'ollama:llama3.1:8b'."""
    return f"{client.provider}:{client.model_name}"


_client_lock = threading.Lock()
_client: LLMClient | None = None
_client_key: str | None = None
_client_override: LLMClient | None = None
_override_active = False


def build_llm_client(settings: Settings) -> LLMClient | None:
    """Instantiate the client for the configured provider (None when no provider is configured)."""
    if not settings.llm_configured:
        return None
    if settings.llm_provider == "ollama":
        from backend.services.ollama_service import OllamaClient  # noqa: PLC0415

        return OllamaClient(settings.ollama_base_url, settings.ollama_model, settings.llm_timeout_seconds,
                            temperature=settings.llm_temperature)
    if settings.llm_provider == "mistral":
        from backend.services.mistral_service import MistralClient  # noqa: PLC0415

        return MistralClient(settings.mistral_api_key, settings.mistral_model, settings.llm_timeout_seconds,
                             temperature=settings.llm_temperature)
    from backend.services.gemini_service import GeminiClient  # noqa: PLC0415

    return GeminiClient(settings.gemini_api_key, settings.gemini_model, settings.llm_timeout_seconds,
                        temperature=settings.llm_temperature)


def get_llm_client(settings: Settings | None = None) -> LLMClient | None:
    """Return the configured (cached) LLM client, or None when generation is disabled."""
    if _override_active:
        return _client_override
    settings = settings or get_settings()
    key = f"{settings.llm_provider}:{settings.llm_model}"
    global _client, _client_key
    with _client_lock:
        if _client_key != key:
            _client = build_llm_client(settings)
            _client_key = key
    return _client


def set_llm_client_override(client: LLMClient | None, active: bool = True) -> None:
    """Inject a fake client (tests, evaluation scripts). `active=False` removes the override."""
    global _client_override, _override_active, _client, _client_key
    _client_override = client
    _override_active = active
    _client, _client_key = None, None
