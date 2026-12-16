# Copyright (c) 2025-2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
Unified, Pydantic-validated YAML configuration loader for multi-provider LLMs.

Configuration precedence for model settings (highest to lowest):
    profile / call-site override -> providers.<p>.models.<m> -> providers.<p>.defaults -> defaults

Configuration precedence for model name selection (highest to lowest):
    explicit override argument -> LLM_MODEL env -> provider-specific env -> providers.<p>.default_model -> fallback
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_FILENAME = "llm_config.yaml"
_SERVICE_ROOT = Path(__file__).resolve().parents[4]


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating either input."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


class ModelSettings(BaseModel):
    """Common provider-agnostic LLM settings plus an explicit provider-specific escape hatch."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout: float | None = Field(default=None, gt=0.0)
    reasoning: bool | None = None
    supports_temperature: bool | None = None
    provider_options: dict[str, Any] = Field(default_factory=dict)


class ProfileConfig(BaseModel):
    """Named task-level generation profile (e.g., ``cypher_generation``, ``playbook_synthesis``)."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout: float | None = Field(default=None, gt=0.0)
    reasoning: bool | None = None
    provider_options: dict[str, Any] = Field(default_factory=dict)


class ProviderConfig(BaseModel):
    """Configuration slice owned by a single LLM supplier (e.g., ``ollama``, ``openai``)."""

    model_config = ConfigDict(extra="forbid")

    default_model: str | None = None
    defaults: ModelSettings = Field(default_factory=ModelSettings)
    models: dict[str, ModelSettings] = Field(default_factory=dict)


class ResolvedModelConfig(BaseModel):
    """Fully merged, read-only effective configuration for a specific ``(provider, model)`` pair."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float | None = None
    reasoning: bool | None = None
    supports_temperature: bool | None = None
    provider_options: dict[str, Any] = Field(default_factory=dict)


class LLMConfig(BaseModel):
    """Root schema for ``llm_config.yaml``."""

    model_config = ConfigDict(extra="forbid")

    defaults: ModelSettings = Field(default_factory=ModelSettings)
    profiles: dict[str, ProfileConfig] = Field(default_factory=dict)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)

    def get_provider_config(self, provider: str) -> ProviderConfig:
        """Return the configuration block for ``provider`` (or an empty default block)."""
        key = provider.strip().lower()
        return self.providers.get(key, ProviderConfig())

    def get_profile(self, profile_name: str) -> ProfileConfig | None:
        """Return a named task profile if configured."""
        return self.profiles.get(profile_name)

    def resolve_model_name(
        self,
        provider: str,
        *,
        explicit_override: str | None = None,
        env_model_name: str | None = None,
        provider_env_model_name: str | None = None,
        fallback: str = "",
    ) -> str:
        """
        Resolve the active model name using strict precedence:
        1. Explicit function override (e.g., CLI/test argument)
        2. Provider-agnostic ``LLM_MODEL`` environment variable
        3. Provider-specific environment variable (e.g., ``OPENAI_MODEL``, ``OLLAMA_MODEL_NAME``)
        4. ``providers.<provider>.default_model`` in ``llm_config.yaml``
        5. Hardcoded ``fallback``
        """
        provider_cfg = self.get_provider_config(provider)
        candidates = (
            explicit_override,
            env_model_name,
            provider_env_model_name,
            provider_cfg.default_model,
            fallback,
        )
        for candidate in candidates:
            if candidate is not None:
                normalized = candidate.strip()
                if normalized:
                    return normalized
        return ""

    def resolve_model_config(self, provider: str, model_name: str) -> ResolvedModelConfig:
        """
        Deep-merge settings for ``(provider, model_name)`` with priority:
        ``providers.<p>.models.<m>`` > ``providers.<p>.defaults`` > ``defaults``.
        """
        provider_key = provider.strip().lower()
        provider_cfg = self.get_provider_config(provider_key)
        model_cfg = provider_cfg.models.get(model_name, ModelSettings())

        layers = (self.defaults, provider_cfg.defaults, model_cfg)
        scalar_fields = (
            "temperature",
            "max_tokens",
            "timeout",
            "reasoning",
            "supports_temperature",
        )

        merged_scalars: dict[str, Any] = {}
        merged_options: dict[str, Any] = {}
        for layer in layers:
            for field_name in scalar_fields:
                value = getattr(layer, field_name)
                if value is not None:
                    merged_scalars[field_name] = value
            if layer.provider_options:
                merged_options = _deep_merge_dicts(merged_options, layer.provider_options)

        return ResolvedModelConfig(
            provider=provider_key,
            model=model_name,
            provider_options=merged_options,
            **merged_scalars,
        )


def resolve_config_path(config_path: Path | str | None = None) -> tuple[Path | None, bool]:
    """
    Determine which ``llm_config.yaml`` path to load.

    Returns ``(path, is_explicit)`` where ``is_explicit`` is ``True`` when the
    caller or ``LLM_CONFIG_PATH`` explicitly designated a path.
    """
    if config_path is not None:
        return Path(config_path), True

    env_override = os.getenv("LLM_CONFIG_PATH", "").strip()
    if env_override:
        return Path(env_override), True

    search_candidates = (
        Path.cwd() / DEFAULT_CONFIG_FILENAME,
        _SERVICE_ROOT / DEFAULT_CONFIG_FILENAME,
    )
    for candidate in search_candidates:
        if candidate.is_file():
            return candidate, False

    return None, False


def load_llm_config(config_path: Path | str | None = None) -> LLMConfig:
    """
    Load and validate ``llm_config.yaml`` into an :class:`LLMConfig` instance.

    - If no config file is found in default search paths, returns an empty default :class:`LLMConfig`.
    - If an explicit path (via argument or ``LLM_CONFIG_PATH``) does not point to a file,
      raises ``FileNotFoundError``.
    - If the YAML is malformed or fails schema validation, raises ``ValueError``.
    """
    resolved_path, is_explicit = resolve_config_path(config_path)

    if resolved_path is None:
        logger.info("No llm_config.yaml found in default search paths; using empty defaults.")
        return LLMConfig()

    if not resolved_path.is_file():
        if is_explicit:
            raise FileNotFoundError(
                f"Configured LLM config file does not exist or is not a file: {resolved_path}"
            )
        logger.info(f"No llm_config.yaml found at {resolved_path}; using empty defaults.")
        return LLMConfig()

    try:
        with resolved_path.open("r", encoding="utf-8") as handle:
            raw_data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse YAML in {resolved_path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Failed to read {resolved_path}: {exc}") from exc

    if raw_data is None:
        return LLMConfig()

    if not isinstance(raw_data, dict):
        raise ValueError(
            f"Invalid structure in {resolved_path}: expected a YAML mapping at top level."
        )

    try:
        return LLMConfig.model_validate(raw_data)
    except ValidationError as exc:
        raise ValueError(f"Invalid LLM configuration in {resolved_path}: {exc}") from exc
