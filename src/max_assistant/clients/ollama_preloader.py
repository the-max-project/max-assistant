# Copyright (c) 2025-2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""Ollama model validation, instantiation, and asynchronous warm-up helpers."""

import asyncio
import logging
import time
from typing import Any, Dict, Optional

import httpx
import ollama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)


def validate_model_capabilities(
        model_name: str,
        base_url: str,
        required_capabilities: tuple[str, ...] = ("tools",),
) -> None:
    """
    Fails fast at startup if the configured model is missing or doesn't support
    what the reasoning graph needs (e.g., tool calling), instead of letting the
    container come up healthy and crash on the first user turn.
    """
    try:
        info = ollama.Client(host=base_url).show(model_name)
    except ollama.ResponseError as e:
        raise RuntimeError(
            f"OLLAMA_MODEL_NAME='{model_name}' could not be loaded from '{base_url}': {e}. "
            f"Check the model name/tag is correct and has been pulled (`ollama pull {model_name}`)."
        ) from e

    capabilities = set(info.capabilities or [])
    missing = [c for c in required_capabilities if c not in capabilities]
    if missing:
        raise RuntimeError(
            f"OLLAMA_MODEL_NAME='{model_name}' does not support required capability(ies) "
            f"{missing} (reports: {sorted(capabilities)}). The reasoning graph binds tools on "
            f"every interactive turn, so this model would crash on the first message. "
            f"Choose a model whose `ollama show {model_name}` output lists 'tools' under Capabilities."
        )

    logger.info(f"✅ Model '{model_name}' validated — capabilities: {sorted(capabilities)}")


def normalize_keep_alive(value: Any) -> int | float | str | None:
    """
    Normalizes Ollama ``keep_alive`` values so unitless numeric strings (e.g. ``"-1"``,
    ``"0"``, ``"300"``) become numbers instead of failing Go's ``time.ParseDuration``
    with ``time: missing unit in duration``. Duration strings with units (e.g. ``"5m"``)
    are preserved unchanged.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            try:
                return float(stripped)
            except ValueError:
                return stripped
    return value


def create_ollama_llm_instance(
        model_name: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout: float | int = 120.0,
        reasoning: bool = True,
        provider_options: Optional[Dict[str, Any]] = None,
) -> ChatOllama:
    """
    Synchronously initializes and returns a ``ChatOllama`` instance using
    already-resolved configuration from ``llm_config.yaml`` and environment overrides.
    """
    logger.info("=" * 50)
    logger.info("🚀 Initializing Ollama instance...")
    logger.info(f"   Model: {model_name}")
    logger.info(f"   Base URL: {base_url}")
    logger.info("=" * 50)

    extra_options = dict(provider_options or {})

    if "keep_alive" in extra_options:
        normalized_keep_alive = normalize_keep_alive(extra_options["keep_alive"])
        if normalized_keep_alive is None:
            extra_options.pop("keep_alive")
        else:
            extra_options["keep_alive"] = normalized_keep_alive

    # Honor explicit num_predict override in provider_options if present
    num_predict = extra_options.pop("num_predict", max_tokens)
    client_kwargs = dict(extra_options.pop("client_kwargs", {}))
    client_kwargs.setdefault("timeout", timeout)

    chat_params: Dict[str, Any] = {
        "model": model_name,
        "temperature": temperature,
        "base_url": base_url,
        "reasoning": reasoning,
        "num_predict": num_predict,
        "client_kwargs": client_kwargs,
        **extra_options,
    }

    logger.info("   Creating ChatOllama with parameters:")
    for key, value in chat_params.items():
        if isinstance(value, dict):
            logger.info(f"     {key}:")
            for sub_key, sub_value in value.items():
                logger.info(f"       {sub_key}: {sub_value}")
        else:
            logger.info(f"     {key}: {value}")

    return ChatOllama(**chat_params)


async def preload_model_async(
        llm: ChatOllama,
        ready_event: Optional[asyncio.Event] = None,
        keep_alive: int | float | str = -1,
        max_retries: int = 10,
        retry_delay: int = 2
):
    """
    Asynchronously preloads a model in Ollama with retry logic.
    This is designed to be run as a background task. It will set the
    provided asyncio.Event upon completion or failure.
    """
    normalized_keep_alive = normalize_keep_alive(keep_alive)
    if normalized_keep_alive is None:
        normalized_keep_alive = -1

    parser = StrOutputParser()
    chain = llm | parser

    retries = 0
    start_time = time.monotonic()

    logger.info(f"🔥 Sending async warm-up request to load '{llm.model}' into memory.")
    try:
        while retries < max_retries:
            try:
                await chain.ainvoke(
                    "Hi",
                    config=RunnableConfig(configurable={"keep_alive": normalized_keep_alive})
                )

                end_time = time.monotonic()
                duration = float(end_time - start_time)

                logger.info("********* ✅ Async warm-up complete! *************")
                logger.info(f" Model '{llm.model}' is ready. Warm-up duration: {duration:.2f} seconds.")
                logger.info("**************************************************")

                return  # Warm-up successful

            except httpx.ConnectError:
                logging.warning("Connection to Ollama service failed during warm-up.")
                retries += 1
                if retries < max_retries:
                    logging.warning(f"Retrying warm-up in {retry_delay} seconds...")
                    await asyncio.sleep(retry_delay)
                else:
                    logging.error(
                        f"Exceeded maximum retries for warm-up of '{llm.model}'. The model may not be preloaded.")
                    return
            except httpx.TimeoutException as e:
                retries += 1
                logger.warning(
                    f"⏳ Ollama warm-up request timed out ({type(e).__name__}) (Attempt {retries}/{max_retries}). "
                    f"Model '{llm.model}' is likely still cold-loading weights in the background. Retrying..."
                )
                if retries < max_retries:
                    await asyncio.sleep(1)
            except Exception as e:
                logging.error(f"\n❌ FAILED TO WARM UP OLLAMA for model '{llm.model}'{type(e).__name__}", exc_info=True)
                logging.error(f"   Error: {e}")
                return
        logger.error(
            f"❌ Exceeded maximum retries ({max_retries}) for warm-up of '{llm.model}'. The model may not be preloaded."
        )
    finally:
        if ready_event:
            ready_event.set()
