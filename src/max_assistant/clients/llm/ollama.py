# Copyright (c) 2025-2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""Ollama LLM provider implementation."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama

from max_assistant import config
from max_assistant.clients.llm.base import (
    LLMProvider,
    LLMResponseMetadata,
    extract_message_text,
)
from max_assistant.clients.llm.config_loader import LLMConfig, load_llm_config
from max_assistant.clients.ollama_preloader import (
    create_ollama_llm_instance,
    preload_model_async,
)

DEFAULT_OLLAMA_MODEL = "llama3"


class OllamaProvider(LLMProvider):
    """Adapter encapsulating Ollama-specific construction, warm-up, binding, and metadata."""

    name: ClassVar[str] = "ollama"

    def create_chat_model(
        self,
        model_name_override: str | None = None,
        llm_config: LLMConfig | None = None,
    ) -> BaseChatModel:
        cfg = llm_config if llm_config is not None else load_llm_config()
        model_name = cfg.resolve_model_name(
            self.name,
            explicit_override=model_name_override,
            env_model_name=config.LLM_MODEL,
            provider_env_model_name=config.OLLAMA_MODEL_NAME,
            fallback=DEFAULT_OLLAMA_MODEL,
        )
        resolved = cfg.resolve_model_config(self.name, model_name)
        return create_ollama_llm_instance(
            model_name=resolved.model,
            base_url=config.OLLAMA_BASE_URL,
            temperature=resolved.temperature if resolved.temperature is not None else 0.0,
            max_tokens=resolved.max_tokens if resolved.max_tokens is not None else 4096,
            timeout=resolved.timeout if resolved.timeout is not None else 120.0,
            reasoning=resolved.reasoning if resolved.reasoning is not None else True,
            provider_options=resolved.provider_options,
        )

    def supports_model_instance(self, llm: Any) -> bool:
        return isinstance(llm, ChatOllama)

    def start_readiness(
        self, llm: BaseChatModel, ready_event: asyncio.Event
    ) -> asyncio.Task | None:
        keep_alive = getattr(llm, "keep_alive", None)
        if keep_alive is None:
            keep_alive = -1
        return asyncio.create_task(
            preload_model_async(
                cast(ChatOllama, llm),
                ready_event=ready_event,
                keep_alive=keep_alive,
            )
        )

    def bind_generation_params(
        self,
        llm: BaseChatModel,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        provider_options: dict[str, Any] | None = None,
        llm_config: LLMConfig | None = None,
    ) -> Runnable:
        options: dict[str, Any] = dict(provider_options or {})
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        return llm.bind(options=options) if options else llm

    def extract_text(self, response: Any, *, strip_thinking: bool = False) -> str:
        text = extract_message_text(response, strip_thinking=strip_thinking)
        if not text and strip_thinking:
            raw_additional = getattr(response, "additional_kwargs", None)
            if isinstance(raw_additional, dict):
                thinking = raw_additional.get("thinking", "")
                if isinstance(thinking, str):
                    text = thinking.strip()
        return text

    def parse_response_metadata(self, response: Any) -> LLMResponseMetadata:
        base = super().parse_response_metadata(response)
        raw_meta = getattr(response, "response_metadata", None)
        metadata = raw_meta if isinstance(raw_meta, dict) else {}

        finish_reason = metadata.get("done_reason") or base.finish_reason
        eval_count = metadata.get("eval_count")
        output_tokens = eval_count if isinstance(eval_count, int) else base.output_tokens
        truncated = base.truncated or (
            isinstance(finish_reason, str) and finish_reason.lower() == "length"
        )
        return LLMResponseMetadata(
            finish_reason=finish_reason,
            truncated=truncated,
            output_tokens=output_tokens,
        )
