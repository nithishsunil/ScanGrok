"""Provider-neutral interface and Gemini implementation for ScanGrok AI."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal, Protocol

ModelTier = Literal["fast", "deep", "cheap"]

DEFAULT_PRIMARY_MODELS = {
    "fast": "gemini-3.8-flash",
    "deep": "gemini-4-argon",
    "cheap": "gemini-3.5-flash-lite",
}
DEFAULT_FALLBACK_MODELS = {
    "fast": "gemini-4-hydrogen",
    "deep": "gemini-4-hydrogen",
    "cheap": "gemini-3.8-flash",
}


class LLMGenerationError(RuntimeError):
    """Raised when all configured model attempts fail."""


class TextGenerationClient(Protocol):
    """Provider-neutral contract consumed by the market analyst."""

    def generate(
        self,
        prompt: str,
        tier: ModelTier = "fast",
        json_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Generate text and optionally request schema-constrained JSON."""


@dataclass(frozen=True)
class LLMConfig:
    """Model routing and generation settings."""

    primary_models: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_PRIMARY_MODELS)
    )
    fallback_models: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_FALLBACK_MODELS)
    )
    temperature: float = 0.2
    max_output_tokens: int = 1200

    def __post_init__(self) -> None:
        required = {"fast", "deep", "cheap"}
        if set(self.primary_models) != required:
            raise ValueError("Primary models must define fast, deep and cheap tiers.")
        if set(self.fallback_models) != required:
            raise ValueError("Fallback models must define fast, deep and cheap tiers.")
        for model in (*self.primary_models.values(), *self.fallback_models.values()):
            if not isinstance(model, str) or not model.strip():
                raise ValueError("Every model name must be a non-empty string.")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not isfinite(self.temperature)
            or not 0 <= self.temperature <= 2
        ):
            raise ValueError("temperature must be between 0 and 2.")
        if (
            isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens < 1
        ):
            raise ValueError("max_output_tokens must be a positive integer.")


@dataclass(frozen=True)
class LLMResponse:
    """Text returned by a model, with auditable routing metadata."""

    text: str
    model: str
    tier: ModelTier
    fallback_used: bool


class GeminiLLMClient:
    """Gemini text-generation adapter with deterministic model fallback.

    The Google SDK is imported lazily. Tests and alternate environments can
    inject a client implementing models.generate_content().
    """

    def __init__(
        self,
        api_key: str | None = None,
        config: LLMConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self._client = client

        if self._client is None:
            selected_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
            if not selected_key:
                raise ValueError("GEMINI_API_KEY is required for Gemini.")
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError(
                    "Install the google-genai package to use Gemini."
                ) from exc
            self._client = genai.Client(api_key=selected_key)

    @classmethod
    def from_settings(
        cls,
        settings: Mapping[str, Any],
        client: Any | None = None,
    ) -> GeminiLLMClient:
        """Build the Gemini adapter from the application's ai settings."""

        if not isinstance(settings, Mapping):
            raise TypeError("settings must be a mapping.")
        ai_settings = settings.get("ai", {})
        if not isinstance(ai_settings, Mapping):
            raise TypeError("ai settings must be a mapping.")
        if ai_settings.get("enabled", True) is not True:
            raise ValueError("AI analysis is disabled in settings.")
        if ai_settings.get("provider", "gemini") != "gemini":
            raise ValueError("Only the Gemini provider is configured in V16.4.")

        models = ai_settings.get("models", {})
        generation = ai_settings.get("generation", {})
        if not isinstance(models, Mapping) or not isinstance(generation, Mapping):
            raise TypeError("AI models and generation settings must be mappings.")

        primary = {
            tier: models.get(tier, DEFAULT_PRIMARY_MODELS[tier])
            for tier in ("fast", "deep", "cheap")
        }
        fallback = {
            tier: models.get(
                f"{tier}_fallback", DEFAULT_FALLBACK_MODELS[tier]
            )
            for tier in ("fast", "deep", "cheap")
        }
        config = LLMConfig(
            primary_models=primary,
            fallback_models=fallback,
            temperature=generation.get("temperature", 0.2),
            max_output_tokens=generation.get("max_output_tokens", 1200),
        )

        api_key_env = ai_settings.get("api_key_env", "GEMINI_API_KEY")
        if not isinstance(api_key_env, str) or not api_key_env.strip():
            raise ValueError("ai.api_key_env must be a non-empty string.")
        return cls(
            api_key=os.getenv(api_key_env),
            config=config,
            client=client,
        )

    def generate(
        self,
        prompt: str,
        tier: ModelTier = "fast",
        json_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Generate text, trying the tier's fallback model after a failure."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")
        if not isinstance(tier, str) or tier not in {"fast", "deep", "cheap"}:
            raise ValueError("tier must be fast, deep or cheap.")
        if json_schema is not None and not isinstance(json_schema, Mapping):
            raise TypeError("json_schema must be a mapping or None.")

        primary = self.config.primary_models[tier]
        fallback = self.config.fallback_models[tier]
        models = [primary]
        if fallback != primary:
            models.append(fallback)

        failures: list[str] = []
        for index, model in enumerate(models):
            generation_config: dict[str, Any] = {
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_output_tokens,
            }
            if json_schema is not None:
                generation_config["response_mime_type"] = "application/json"
                generation_config["response_json_schema"] = dict(json_schema)

            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=generation_config,
                )
                text = getattr(response, "text", None)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Model returned an empty text response.")
                if json_schema is not None:
                    json.loads(text)
                return LLMResponse(
                    text=text.strip(),
                    model=model,
                    tier=tier,
                    fallback_used=index > 0,
                )
            # Provider SDKs expose different exception classes across API,
            # transport, quota, and response errors. Fallback is intentional
            # for any failed provider attempt; preserve the exception details.
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{model}: {type(exc).__name__}: {exc}")

        details = "; ".join(failures)
        raise LLMGenerationError(
            f"All configured {tier} models failed. {details}"
        )
