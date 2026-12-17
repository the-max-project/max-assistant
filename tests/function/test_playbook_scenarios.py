import pytest
from contextlib import nullcontext

from max_assistant.clients.neo4j_client import Neo4jClient
from max_assistant.config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD
from max_assistant.utils.clock import app_clock
from tests.function.test_runner import execute_scenario_workflow
from tests.function.types import ScenarioResult


async def _cleanup_stale_playbook_tasks() -> None:
    """Removes leftover PENDING playbook tasks from previous test runs."""
    db_client = await Neo4jClient.create(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    try:
        await db_client.execute_query(
            """
            MATCH (p:Playbook)
            OPTIONAL MATCH (p)-[:HAS_ITEM]->(pi:PlaybookItem)
            DETACH DELETE pi, p
            """,
            {},
        )
        await db_client.execute_query(
            """
            MATCH (t:Task)
            WHERE t.source = 'PLAYBOOK' OR t.status = 'PENDING'
            DETACH DELETE t
            """,
            {},
        )
    finally:
        await db_client.close()


@pytest.mark.asyncio
async def test_execute_playbook_yaml_workflow(playbook_scenario_data, model_name, data_epoch, request):
    """
    Executes playbook test scenarios sourced from the playbook_scenarios directory.
    """
    await _cleanup_stale_playbook_tasks()

    results: ScenarioResult = {}
    request.node.results = results

    raw_frozen_time = playbook_scenario_data.get("freeze_time")
    time_ctx = (
        app_clock.override(raw_frozen_time, scale=1.0, epoch=data_epoch)
        if raw_frozen_time
        else nullcontext()
    )

    with time_ctx as sim_clock:
        await execute_scenario_workflow(
            username=playbook_scenario_data["username"],
            steps=playbook_scenario_data["steps"],
            model_name=model_name,
            scenario_request=request,
            results=results,
            frozen_time=sim_clock,
            data_epoch=data_epoch,
        )