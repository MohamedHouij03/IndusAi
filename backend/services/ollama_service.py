"""Local LLM inference through Ollama with JSON-schema structured outputs.

The Pydantic schema is passed in the `format` field and the answer is validated (one retry on mismatch).
`warm_up()` loads the model with a long timeout and `keep_alive` keeps it in memory, so the first question
is not slowed down by model loading.
"""

from __future__ import annotations

import json
import logging
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from backend.services.llm_service import LLMError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class OllamaClient:
    provider = "ollama"

    keep_alive = "30m"
    load_timeout_seconds = 600

    def __init__(self, base_url: str, model: str, timeout_seconds: int = 180, max_attempts: int = 2,
                 temperature: float = 0.0) -> None:
        self.model_name = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_attempts = max_attempts
        self._temperature = temperature

    def ping(self) -> bool:
        """True when the Ollama server answers and the model is available locally."""
        try:
            response = httpx.get(f"{self._base_url}/api/tags", timeout=3)
            response.raise_for_status()
        except httpx.HTTPError:
            return False
        names = {model.get("name", "") for model in response.json().get("models", [])}
        return self.model_name in names or f"{self.model_name}:latest" in names

    def warm_up(self) -> float:
        """Load the model into memory (no generation). Returns the load time in seconds; raises LLMError."""
        started = time.perf_counter()
        try:
            response = httpx.post(f"{self._base_url}/api/generate",
                                  json={"model": self.model_name, "keep_alive": self.keep_alive},
                                  timeout=self.load_timeout_seconds)
        except httpx.ConnectError as exc:
            raise LLMError(f"Ollama server unreachable at {self._base_url} (is `ollama serve` running?).") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama could not load '{self.model_name}': {exc!r}") from exc
        if response.status_code == 404:
            raise LLMError(f"Ollama model '{self.model_name}' is not installed (ollama pull {self.model_name}).")
        if response.status_code >= 400:
            raise LLMError(f"Ollama could not load '{self.model_name}': HTTP {response.status_code} {response.text[:200]}")
        return time.perf_counter() - started

    def generate_json(self, prompt: str, schema: type[T], system_instruction: str) -> T:
        body = {
            "model": self.model_name,
            "stream": False,
            "keep_alive": self.keep_alive,
            "format": schema.model_json_schema(),
            "options": {"temperature": self._temperature, "num_ctx": 8192, "seed": 42},
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
        }
        last_error: str | None = None
        for attempt in range(1, self._max_attempts + 1):
            started = time.perf_counter()
            try:
                response = httpx.post(f"{self._base_url}/api/chat", json=body, timeout=self._timeout)
                if response.status_code == 404:
                    raise LLMError(f"Ollama model '{self.model_name}' is not installed (ollama pull {self.model_name}).")
                response.raise_for_status()
                content = response.json()["message"]["content"]
                result = schema.model_validate(json.loads(content))
                logger.info("ollama call succeeded", extra={"model": self.model_name, "schema": schema.__name__,
                            "attempt": attempt, "duration_ms": round((time.perf_counter() - started) * 1000)})
                return result
            except ValidationError as exc:
                last_error = f"response does not match the schema: {exc}"
                logger.warning("ollama response failed validation", extra={"attempt": attempt})
            except httpx.ConnectError as exc:
                raise LLMError(f"Ollama server unreachable at {self._base_url} (is `ollama serve` running?).") from exc
            except httpx.TimeoutException as exc:
                last_error = (f"no answer within {self._timeout} s ({type(exc).__name__}); the model may still be "
                              "loading: retry, or raise LLM_TIMEOUT_SECONDS")
                logger.warning("ollama call timed out", extra={"attempt": attempt, "timeout_s": self._timeout})
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                last_error = repr(exc)
                logger.warning(f"ollama call error: {exc!r}", extra={"attempt": attempt})
        raise LLMError(f"Ollama call failed after {self._max_attempts} attempts: {last_error}")
