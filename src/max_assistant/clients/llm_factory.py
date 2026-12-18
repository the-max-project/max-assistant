# Copyright (c) 2025-2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
Provider-agnostic LLM factory, registry, profile binding, and invocation facade.

Application code (services, agents, graphs, and tools) should depend ONLY on
this module and LangChain's ``BaseChatModel``/``Runnable`` abstractions—never on
concrete provider classes (``ChatOllama``, ``ChatOpenAI``, etc.) or
provider-specific parameters (``options``, ``num_predict``, ``done_reason``, ...).

To add a third (or Nth) LLM provider:
1. Implement :class:`LLMProvider` under ``max_assistant.clients.llm``.
2. Register it via :func:`register_provider`.
3. Optionally add its section under ``providers.<name>`` in ``llm_config.yaml``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Sequence
import weakref

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from max_assistant import config
from max_assistant.clients.llm.base import (
    DefaultLLMProvider,
    LLMProvider,
    LLMResponseMetadata,
    extract_message_text,
)
from max_assistant.clients.llm.config_loader import (
    LLMConfig,
    ModelSettings,
    ProfileConfig,
    ProviderConfig,
    ResolvedModelConfig,
    load_llm_config,
)
from max_assistant.clients.llm.ollama import OllamaProvider
from max_assistant.clients.llm.openai import OpenAIProvider

logger = logging.getLogger(__name__)

_DEFAULT_PROVIDER = DefaultLLMProvider()
_PROVIDERS: dict[str, LLMProvider] = {}
_INSTANCE_PROVIDERS: dict[int, tuple[weakref.ref[Any], LLMProvider]] = {}


def register_provider(provider: LLMProvider) -> None:
    """Register an :class:`LLMProvider` instance under its normalized ``name``."""
    key = provider.name.strip().lower()
    if not key:
        raise ValueError("LLMProvider.name must not be blank.")
    _PROVIDERS[key] = provider


def unregister_provider(name: str) -> None:
    """Remove a registered provider by name (primarily useful in tests)."""
    _PROVIDERS.pop(name.strip().lower(), None)


def get_supported_providers() -> tuple[str, ...]:
    """Return the tuple of currently registered LLM provider names."""
    return tuple(_PROVIDERS.keys())


def get_provider(provider: str) -> LLMProvider:
    """Look up a registered provider by name or raise a sanitized ``ValueError``."""
    supported = get_supported_providers()
    key = provider.strip().lower() if isinstance(provider, str) else ""
    adapter = _PROVIDERS.get(key)
    if adapter is None:
        raise ValueError(f"Unsupported LLM_PROVIDER; expected one of {supported}.")
    return adapter


def _track_llm_provider(llm: Any, provider: LLMProvider) -> None:
    """Associate a constructed model instance with its owning provider without leaking memory."""
    try:
        llm_id = id(llm)
        ref = weakref.ref(llm)
        _INSTANCE_PROVIDERS[llm_id] = (ref, provider)

        def _cleanup(
            target_id: int = llm_id,
            expected_ref: weakref.ref[Any] = ref,
        ) -> None:
            entry = _INSTANCE_PROVIDERS.get(target_id)
            if entry is not None and entry[0] is expected_ref:
                _INSTANCE_PROVIDERS.pop(target_id, None)

        weakref.finalize(llm, _cleanup)
    except TypeError:
        # Fallback to `supports_model_instance` if an object is not weakref-able.
        pass


def resolve_provider_for_llm(llm: Any | None) -> LLMProvider:
    """
    Resolve the owning :class:`LLMProvider` for a given model instance.

    Resolution order:
    1. Exact instance registration recorded by :func:`create_llm`.
    2. Registered provider claiming ownership via ``supports_model_instance``.
    3. :class:`DefaultLLMProvider` fallback (e.g., for test mocks).
    """
    if llm is None:
        return _DEFAULT_PROVIDER

    entry = _INSTANCE_PROVIDERS.get(id(llm))
    if entry is not None:
        ref, provider = entry
        if ref() is llm:
            return provider

    for provider in _PROVIDERS.values():
        if provider.supports_model_instance(llm):
            return provider

    return _DEFAULT_PROVIDER


# Register built-in providers.
register_provider(OllamaProvider())
register_provider(OpenAIProvider())


def create_llm(
    provider: str,
    model_name_override: str | None = None,
    *,
    llm_config: LLMConfig | None = None,
) -> BaseChatModel:
    """Create a chat model using the registered provider named ``provider``."""
    adapter = get_provider(provider)

    if model_name_override is not None:
        model_name_override = model_name_override.strip()
        if not model_name_override:
            raise ValueError("model_name_override must not be blank.")

    llm = adapter.create_chat_model(
        model_name_override=model_name_override,
        llm_config=llm_config,
    )
    _track_llm_provider(llm, adapter)
    return llm


def start_readiness(
    llm: BaseChatModel,
    provider: str | None,
    ready_event: asyncio.Event,
) -> asyncio.Task | None:
    """Trigger optional provider-specific model readiness/warm-up."""
    adapter = (
        get_provider(provider)
        if provider is not None
        else resolve_provider_for_llm(llm)
    )
    return adapter.start_readiness(llm, ready_event)


def bind_generation_params(
    llm: BaseChatModel,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    provider_options: dict[str, Any] | None = None,
    llm_config: LLMConfig | None = None,
) -> Runnable:
    """
    Bind provider-agnostic generation parameters (``temperature``, ``max_tokens``,
    and optional ``provider_options``) onto ``llm`` using its owning provider's
    native parameter conventions.
    """
    adapter = resolve_provider_for_llm(llm)
    return adapter.bind_generation_params(
        llm,
        temperature=temperature,
        max_tokens=max_tokens,
        provider_options=provider_options,
        llm_config=llm_config,
    )


def bind_profile(
    llm: BaseChatModel,
    profile_name: str,
    *,
    default_temperature: float | None = None,
    default_max_tokens: int | None = None,
    llm_config: LLMConfig | None = None,
) -> Runnable:
    """
    Bind a named task profile from ``llm_config.yaml`` (e.g. ``cypher_generation``,
    ``playbook_synthesis``) onto ``llm``, falling back to provided defaults when
    a profile or individual field is not specified in YAML.
    """
    cfg = llm_config if llm_config is not None else load_llm_config()
    profile = cfg.get_profile(profile_name)

    temperature = (
        profile.temperature
        if profile is not None and profile.temperature is not None
        else default_temperature
    )
    max_tokens = (
        profile.max_tokens
        if profile is not None and profile.max_tokens is not None
        else default_max_tokens
    )
    provider_options = profile.provider_options if profile is not None else None

    return bind_generation_params(
        llm,
        temperature=temperature,
        max_tokens=max_tokens,
        provider_options=provider_options,
        llm_config=cfg,
    )


def get_profile_timeout(
    profile_name: str,
    *,
    default: float = 90.0,
    llm_config: LLMConfig | None = None,
) -> float:
    """Return the timeout configured for ``profile_name`` in ``llm_config.yaml``, or ``default``."""
    cfg = llm_config if llm_config is not None else load_llm_config()
    profile = cfg.get_profile(profile_name)
    if profile is not None and profile.timeout is not None:
        return profile.timeout
    return default


def bind_tools(llm: BaseChatModel, tools: Sequence[Any]) -> Runnable:
    """Bind LangChain tools onto ``llm`` using its owning provider's conventions."""
    adapter = resolve_provider_for_llm(llm)
    return adapter.bind_tools(llm, tools)


def extract_response_text(
    response: Any,
    llm: BaseChatModel | None = None,
    *,
    strip_thinking: bool = False,
) -> str:
    """Extract plain text from an LLM response regardless of provider or response format."""
    if llm is None:
        return extract_message_text(response, strip_thinking=strip_thinking)
    adapter = resolve_provider_for_llm(llm)
    return adapter.extract_text(response, strip_thinking=strip_thinking)


def get_response_metadata(
    response: Any,
    llm: BaseChatModel | None = None,
) -> LLMResponseMetadata:
    """Extract normalized finish-reason / truncation / token metadata from an LLM response."""
    adapter = resolve_provider_for_llm(llm)
    return adapter.parse_response_metadata(response)


async def invoke_model(
    chain: Runnable,
    inputs: Any,
    llm: BaseChatModel | None = None,
) -> Any:
    """Invoke a LangChain Runnable chain with normalized provider-aware error handling."""
    adapter = resolve_provider_for_llm(llm)
    return await adapter.invoke_chain(chain, inputs)


__all__ = [
    "DefaultLLMProvider",
    "LLMConfig",
    "LLMProvider",
    "LLMResponseMetadata",
    "ModelSettings",
    "OllamaProvider",
    "OpenAIProvider",
    "ProfileConfig",
    "ProviderConfig",
    "ResolvedModelConfig",
    "bind_generation_params",
    "bind_profile",
    "bind_tools",
    "config",
    "create_llm",
    "extract_message_text",
    "extract_response_text",
    "get_profile_timeout",
    "get_provider",
    "get_response_metadata",
    "get_supported_providers",
    "invoke_model",
    "load_llm_config",
    "register_provider",
    "resolve_provider_for_llm",
    "start_readiness",
    "unregister_provider",
]
