import time
import httpx
import asyncio
import logging
from typing import Optional, Dict, Any

import ollama
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnableConfig
from langchain_core.output_parsers import StrOutputParser

from max_assistant.config_loader import load_ollama_config, get_ollama_params, get_model_name_from_config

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


def create_ollama_llm_instance(
        model_name: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout: float | int = 120.0,
        config_options: Optional[Dict[str, Any]] = None
) -> ChatOllama:
    """
    Synchronously initializes and returns a ChatOllama instance.
    Supports configuration from YAML file.
    """
    # Load the configuration
    config = load_ollama_config()
    
    # Get the final model name (from env var or config)
    final_model_name = get_model_name_from_config(config, model_name)
    
    logger.info("=" * 50)
    logger.info("🚀 Initializing Ollama instance...")
    logger.info(f"   Model: {final_model_name}")
    logger.info(f"   Base URL: {base_url}")
    logger.info("=" * 50)

    # Get configuration parameters from YAML
    params = get_ollama_params(final_model_name, config)
    
    # Override with parameters passed in function (highest priority)
    if config_options:
        params.update(config_options)
        
    # Extract top-level parameters that need special handling
    temp = params.pop('temperature', temperature)
    reasoning = params.pop('reasoning', True)
    num_predict = params.pop('num_predict', 4096)  # Allow override from config
    format_param = params.pop('format', None)  # Allow override from config
    
    # Process options - these should be passed directly to ChatOllama constructor
    options = params.get('options', {})
    
    # Build the ChatOllama parameters
    chat_params = {
        'model': final_model_name,
        'temperature': temp,
        'base_url': base_url,  # Always use the passed base_url from environment
        'reasoning': reasoning,
        'num_predict': num_predict,
        'client_kwargs': {"timeout": timeout},
        **options  # Spread options directly into chat_params
    }
    
    # Add format parameter if specified
    if format_param:
        chat_params['format'] = format_param
    
    logger.info("   Creating ChatOllama with parameters:")
    for key, value in chat_params.items():
        if isinstance(value, dict):
            logger.info(f"     {key}:")
            for sub_key, sub_value in value.items():
                logger.info(f"       {sub_key}: {sub_value}")
        else:
            logger.info(f"     {key}: {value}")
    
    llm = ChatOllama(**chat_params)
    return llm


async def preload_model_async(
        llm: ChatOllama,
        ready_event: Optional[asyncio.Event] = None,
        keep_alive: str = "-1",
        max_retries: int = 10,
        retry_delay: int = 2
):
    """
    Asynchronously preloads a model in Ollama with retry logic.
    This is designed to be run as a background task. It will set the
    provided asyncio.Event upon completion or failure.
    """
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
                    config=RunnableConfig(configurable={"keep_alive": keep_alive})
                )

                end_time = time.monotonic()
                duration = float(end_time - start_time)

                logger.info( "********* ✅ Async warm-up complete! *************")
                logger.info( f" Model '{llm.model}' is ready. Warm-up duration: {duration:.2f} seconds.")
                logger.info( "**************************************************")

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
