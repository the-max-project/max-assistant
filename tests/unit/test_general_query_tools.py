import json
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
import pytest

from max_assistant.clients import llm_factory
from max_assistant.clients.llm import LLMProvider
from max_assistant.tools.general_query_tools import GeneralQueryTools


def test_parse_cypher_from_markdown_block():
    """Verifies parsing logic handles standard markdown fenced code blocks cleanly."""
    tools = GeneralQueryTools(db_client=MagicMock(), llm=MagicMock())
    response = "```cypher\nMATCH (n) RETURN n\n```"
    assert tools._parse_cypher_from_response(response) == "MATCH (n) RETURN n"


def test_parse_cypher_from_plain_query():
    """Verifies parsing logic leaves standard queries untouched if no markdown exists."""
    tools = GeneralQueryTools(db_client=MagicMock(), llm=MagicMock())
    response = "MATCH (n) RETURN n LIMIT 1"
    assert tools._parse_cypher_from_response(response) == "MATCH (n) RETURN n LIMIT 1"


def test_parse_cypher_from_invalid_response_returns_safe_error_query():
    """Verifies that unstructured conversation triggers a fallback string error statement."""
    tools = GeneralQueryTools(db_client=MagicMock(), llm=MagicMock())
    response = "This is not a query"
    parsed = tools._parse_cypher_from_response(response)
    assert parsed == "RETURN 'Error: Could not parse Cypher query from LLM response'"


def test_general_query_tools_binds_provider_specific_params_for_openai():
    """Ensures ChatOpenAI never receives Ollama-only `options` kwargs."""
    openai_llm = ChatOpenAI(model="gpt-5", api_key="test-key", base_url="https://example.test/v1")
    tools = GeneralQueryTools(db_client=MagicMock(), llm=openai_llm)
    assert "options" not in tools.bound_llm.kwargs
    assert tools.bound_llm.kwargs == {"max_tokens": 2048}


def test_general_query_tools_binds_provider_specific_params_for_ollama():
    """Ensures ChatOllama continues receiving Ollama `options` kwargs."""
    ollama_llm = ChatOllama(model="llama3")
    tools = GeneralQueryTools(db_client=MagicMock(), llm=ollama_llm)
    assert tools.bound_llm.kwargs == {"options": {"temperature": 0.0, "num_predict": 2048}}


def test_general_query_tools_works_with_registered_third_provider():
    """Ensures GeneralQueryTools works with any future provider without modification."""
    bound_calls: list[dict[str, Any]] = []

    class ThirdPartyProvider(LLMProvider):
        name: ClassVar[str] = "third_party_test"

        def create_chat_model(self, model_name_override: str | None = None, llm_config=None):
            mock_llm = MagicMock()
            mock_llm.bind.side_effect = lambda **kw: (bound_calls.append(kw) or MagicMock())
            return mock_llm

        def bind_generation_params(
            self, llm, *, temperature=None, max_tokens=None, provider_options=None, llm_config=None
        ):
            return llm.bind(custom_temp=temperature, max_output_tokens=max_tokens)

    llm_factory.register_provider(ThirdPartyProvider())
    try:
        llm = llm_factory.create_llm("third_party_test")
        tools = GeneralQueryTools(db_client=MagicMock(), llm=llm)
        assert bound_calls == [{"custom_temp": 0.0, "max_output_tokens": 2048}]
        assert tools.query_timeout == 90.0
    finally:
        llm_factory.unregister_provider("third_party_test")


def test_general_query_tools_respects_yaml_profile_overrides(tmp_path, monkeypatch):
    """Ensures cypher_generation profile values in llm_config.yaml drive tool settings."""
    custom_cfg = tmp_path / "llm_config.yaml"
    custom_cfg.write_text(
        "profiles:\n  cypher_generation:\n    temperature: 0.1\n    max_tokens: 3072\n    timeout: 42.0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_CONFIG_PATH", str(custom_cfg))

    ollama_llm = ChatOllama(model="gemma4:26B")
    tools = GeneralQueryTools(db_client=MagicMock(), llm=ollama_llm)
    assert tools.bound_llm.kwargs == {"options": {"temperature": 0.1, "num_predict": 3072}}
    assert tools.query_timeout == 42.0


@pytest.mark.asyncio
async def test_answer_general_question_happy_path():
    """
    Verifies that a valid question successfully triggers Cypher generation
    and executes it directly against the Neo4j client cluster.
    """
    db_client = MagicMock()
    db_client.get_schema = AsyncMock(return_value=json.dumps({"node_labels": ["User"]}))
    db_client.execute_query = AsyncMock(return_value={"data": [{"name": "A"}]})

    mock_chain = MagicMock()
    mock_chain.ainvoke = AsyncMock(return_value=MagicMock(content="```cypher\nMATCH (n) RETURN n\n```"))

    tools = GeneralQueryTools(db_client=db_client, llm=MagicMock())

    with patch.object(tools, "cypher_generation_chain", mock_chain):
        result = await tools.general_db_query(
            question="who is my father?",
            user_info={"user": {"id": 1}}
        )

    parsed = json.loads(result)
    assert parsed == {"data": [{"name": "A"}]}
    db_client.execute_query.assert_awaited_once()


@pytest.mark.asyncio
async def test_answer_general_question_handles_openai_responses_content_blocks():
    """Verifies OpenAI Responses API reasoning + text content blocks parse cleanly."""
    db_client = MagicMock()
    db_client.execute_query = AsyncMock(return_value={"data": [{"firstName": "Betty"}]})

    openai_llm = ChatOpenAI(model="gpt-5", api_key="test-key", base_url="https://example.test/v1")
    tools = GeneralQueryTools(db_client=db_client, llm=openai_llm)

    responses_ai_msg = AIMessage(
        content=[
            {"type": "reasoning", "summary": [], "encrypted_content": "opaque"},
            {"type": "text", "text": "```cypher\nMATCH (f:Friend) RETURN f.firstName\n```"},
        ],
        response_metadata={"status": "completed"},
    )
    mock_chain = MagicMock()
    mock_chain.ainvoke = AsyncMock(return_value=responses_ai_msg)

    with patch.object(tools, "cypher_generation_chain", mock_chain):
        result = await tools.general_db_query(
            question="which of my friends are older than i am?",
            user_info={"user": {"id": "1"}},
        )

    assert json.loads(result) == {"data": [{"firstName": "Betty"}]}
    db_client.execute_query.assert_awaited_once_with(
        "MATCH (f:Friend) RETURN f.firstName",
        params={"user_id": "1"},
    )


@pytest.mark.asyncio
async def test_answer_general_question_database_unavailable_error():
    """Verifies that a Neo4jClientError is captured and converted to a safe JSON string payload."""
    from max_assistant.clients.neo4j_client import Neo4jClientError

    db_client = MagicMock()
    db_client.get_schema = AsyncMock(return_value=json.dumps({"node_labels": ["User"]}))
    db_client.execute_query = AsyncMock(side_effect=Neo4jClientError("Connection refused by host"))

    mock_chain = MagicMock()
    mock_chain.ainvoke = AsyncMock(return_value=MagicMock(content="MATCH (n) RETURN n"))

    tools = GeneralQueryTools(db_client=db_client, llm=MagicMock())

    with patch.object(tools, "cypher_generation_chain", mock_chain):
        result = await tools.general_db_query(
            question="show all entries",
            user_info={"user": {"id": 2}}
        )

    parsed = json.loads(result)
    assert parsed["error"] == "Database_Unavailable"
    assert "Connection refused" in parsed["details"]


def test_get_tools_exposes_expected_names():
    """Enforces that GeneralQueryTools registers the exact public capability names list."""
    tools = GeneralQueryTools(db_client=MagicMock(), llm=MagicMock())
    tool_names = {tool.name for tool in tools.get_tools()}

    expected_tools = {
        "general_db_query"
    }

    assert tool_names == expected_tools
