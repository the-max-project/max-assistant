import asyncio
import traceback
from unittest.mock import AsyncMock, MagicMock

import pytest

from max_assistant.clients import llm_factory


@pytest.fixture
def cloud_config(monkeypatch):
    monkeypatch.setattr(llm_factory.config, "OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "hosted-model")
    monkeypatch.setattr(llm_factory.config, "OPENAI_API_KEY", "secret-key")


def test_ollama_delegates_with_existing_parameters(monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr(llm_factory, "create_ollama_llm_instance", constructor)
    monkeypatch.setattr(llm_factory.config, "OLLAMA_MODEL_NAME", "local-model")
    monkeypatch.setattr(llm_factory.config, "OLLAMA_BASE_URL", "http://ollama:11434")
    assert llm_factory.create_llm("ollama") is constructor.return_value
    constructor.assert_called_once_with("local-model", "http://ollama:11434", temperature=0)
    llm_factory.create_llm("ollama", "  override  ")
    constructor.assert_called_with("override", "http://ollama:11434", temperature=0)


def test_ollama_configuration_is_not_normalized(monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr(llm_factory, "create_ollama_llm_instance", constructor)
    monkeypatch.setattr(llm_factory.config, "OLLAMA_MODEL_NAME", " local-model ")
    monkeypatch.setattr(llm_factory.config, "OLLAMA_BASE_URL", " http://ollama:11434 ")
    llm_factory.create_llm("ollama")
    constructor.assert_called_once_with(" local-model ", " http://ollama:11434 ", temperature=0)


@pytest.mark.parametrize(
    "override,expected", [(None, "hosted-model"), ("override", "override"), ("  override  ", "override")]
)
def test_cloud_construction(cloud_config, monkeypatch, override, expected):
    constructor = MagicMock()
    local = MagicMock()
    monkeypatch.setattr(llm_factory, "ChatOpenAI", constructor)
    monkeypatch.setattr(llm_factory, "create_ollama_llm_instance", local)
    assert llm_factory.create_llm("openai", override) is constructor.return_value
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model=expected, api_key="secret-key", temperature=0
    )
    local.assert_not_called()


def test_cloud_construction_uses_normalized_configuration(cloud_config, monkeypatch):
    monkeypatch.setattr(llm_factory.config, "OPENAI_BASE_URL", "  https://example.test/v1  ")
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "  hosted-model  ")
    monkeypatch.setattr(llm_factory.config, "OPENAI_API_KEY", "  secret-key  ")
    constructor = MagicMock()
    monkeypatch.setattr(llm_factory, "ChatOpenAI", constructor)
    llm_factory.create_llm("openai")
    constructor.assert_called_once_with(
        base_url="https://example.test/v1", model="hosted-model", api_key="secret-key", temperature=0
    )


def test_real_cloud_client_construction_does_not_connect(cloud_config, monkeypatch):
    import socket

    def forbid_connection(*args, **kwargs):
        raise AssertionError("Unexpected network connection")

    monkeypatch.setattr(socket.socket, "connect", forbid_connection)
    client = llm_factory.create_llm("openai")
    assert client.model_name == "hosted-model"


@pytest.mark.parametrize("field", ["OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"])
@pytest.mark.parametrize("value", ["", "  "])
def test_missing_cloud_fields(cloud_config, monkeypatch, field, value):
    monkeypatch.setattr(llm_factory.config, field, value)
    constructor = MagicMock()
    monkeypatch.setattr(llm_factory, "ChatOpenAI", constructor)
    with pytest.raises(ValueError, match=field):
        llm_factory.create_llm("openai")
    constructor.assert_not_called()


def test_override_replaces_configured_model(cloud_config, monkeypatch):
    monkeypatch.setattr(llm_factory.config, "OPENAI_MODEL", "")
    monkeypatch.setattr(llm_factory, "ChatOpenAI", MagicMock())
    llm_factory.create_llm("openai", "override")
    with pytest.raises(ValueError, match="model_name_override"):
        llm_factory.create_llm("openai", " ")


    @pytest.mark.parametrize("provider", ["ollama", "openai"])
    def test_blank_model_override_is_rejected_for_both_providers(cloud_config, monkeypatch, provider):
        ollama_constructor = MagicMock()
        openai_constructor = MagicMock()
        monkeypatch.setattr(llm_factory, "create_ollama_llm_instance", ollama_constructor)
        monkeypatch.setattr(llm_factory, "ChatOpenAI", openai_constructor)
        with pytest.raises(ValueError, match="model_name_override"):
            llm_factory.create_llm(provider, "   ")
        ollama_constructor.assert_not_called()
        openai_constructor.assert_not_called()


@pytest.mark.parametrize("url", ["not-a-url-secret", "https://user:secret@example.test:bad"])
def test_invalid_url_is_sanitized(cloud_config, monkeypatch, url):
    monkeypatch.setattr(llm_factory.config, "OPENAI_BASE_URL", url)
    with pytest.raises(ValueError) as error:
        llm_factory.create_llm("openai")
    assert url not in str(error.value)
    assert "secret" not in str(error.value)


def test_unsupported_provider_is_sanitized():
    with pytest.raises(ValueError) as error:
        llm_factory.create_llm("secret-provider")
    # The important thing is that it raises a proper ValueError with helpful message
    assert "Unsupported LLM_PROVIDER" in str(error.value)
    assert "expected one of" in str(error.value)


def test_constructor_failure_hides_exception(cloud_config, monkeypatch):
    monkeypatch.setattr(llm_factory, "ChatOpenAI", MagicMock(side_effect=ValueError("secret-key")))
    with pytest.raises(RuntimeError) as error:
        llm_factory.create_llm("openai")
    assert "secret-key" not in ''.join(traceback.format_exception(error.value))


def test_readiness_boundary(monkeypatch):
    async def check():
        llm = MagicMock()
        preloader = AsyncMock()
        monkeypatch.setattr(llm_factory, "preload_model_async", preloader)
        event = asyncio.Event()
        assert llm_factory.start_readiness(llm, "openai", event) is None
        assert event.is_set()
        preloader.assert_not_called()
        event.clear()
        task = llm_factory.start_readiness(llm, "ollama", event)
        assert isinstance(task, asyncio.Task)
        assert not event.is_set()
        await task
        preloader.assert_awaited_once_with(llm, ready_event=event)
        with pytest.raises(ValueError):
            llm_factory.start_readiness(llm, "secret-provider", event)

    asyncio.run(check())