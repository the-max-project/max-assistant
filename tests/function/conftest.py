# tests/conftest.py
import asyncio
import os
import json
import socket
from urllib import request
import pytest
from pathlib import Path
from datetime import date, datetime

import yaml
from dotenv import load_dotenv




# Find the workspace root based on this file's position
TESTS_DIR = Path(__file__).parent.resolve()
WORKSPACE_ROOT = TESTS_DIR.parent
SCENARIOS_DIR = TESTS_DIR / 'ro_scenarios'
PLAYBOOK_SCENARIOS_DIR = TESTS_DIR / 'playbook_scenarios'

# set up filename to record results
RESULTS_DIR = TESTS_DIR / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"test_run_{timestamp}.jsonl"
RESULTS_FILE = RESULTS_DIR / filename

# Initialize local env variables before importing local files
local_env = WORKSPACE_ROOT / '..' / '.env.local'

if local_env.exists():
    load_dotenv(local_env)
else:
    print(f"[TEST SETUP] Warning: Root env file not found at {local_env}")

from tests.function.time_utils import fetch_data_epoch
from tests.function.validators import build_steps_from_yaml
from max_assistant.clients.llm_factory import load_llm_config
from max_assistant.clients.neo4j_client import Neo4jClient
from max_assistant.config import (
    OLLAMA_MODEL_NAME,
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD,
    OLLAMA_BASE_URL,
    LLM_PROVIDER,
)

DEFAULT_OLLAMA_MODEL = load_llm_config().resolve_model_name(
    "ollama",
    provider_env_model_name=OLLAMA_MODEL_NAME,
    fallback="gemma4:e4b",
)

# Define models to test (override via env var or list here)
MODELS_TO_TEST = [
    model.strip()
    for model in os.getenv("TEST_MODELS", DEFAULT_OLLAMA_MODEL).split(",")
]

SEMANTIC_VALIDATOR_MODEL = os.getenv("SEMANTIC_VALIDATOR_MODEL")


def pytest_addoption(parser):
    group = parser.getgroup("functional diagnostics")
    group.addoption("--dump-checkpoints", action="store_true", help="Print scenario checkpoint histories")
    group.addoption("--show-passed-stdout", action="store_true", help="Print captured stdout for passing tests")


def verify_neo4j_connectivity(uri: str) -> bool:
    # noinspection PyBroadException
    try:
        clean_address = uri.replace("bolt://", "").replace("neo4j://", "")
        host, port = clean_address.split(":")
        with socket.create_connection((host, int(port)), timeout=2.0):
            return True
    except Exception:
        return False


def verify_ollama_connectivity(url: str) -> bool:
    # noinspection PyBroadException
    try:
        base_url = url.rstrip("/")
        with request.urlopen(f"{base_url}/", timeout=2.0) as response:
            return response.getcode() == 200
    except Exception:
        return False


def verify_ollama_model_pulled(url: str, model_name: str) -> bool:
    """Hits the local Ollama registry catalog to ensure the requested model is pulled."""
    # noinspection PyBroadException
    try:
        base_url = url.rstrip("/")
        # Hit Ollama's local tags listing endpoint
        with request.urlopen(f"{base_url}/api/tags", timeout=3.0) as response:
            if response.getcode() != 200:
                return False

            data = json.loads(response.read().decode())
            # Extract names from the list of downloaded models
            local_models = [model["name"] for model in data.get("models", [])]

            # Check for direct match or tagless match (Ollama assumes :latest if omitted)
            if model_name in local_models:
                return True
            if ":" not in model_name and f"{model_name}:latest" in local_models:
                return True

            return False
    except Exception:
        return False


@pytest.fixture(scope="session", autouse=True)
def ensure_required_services_are_alive():
    """Pre-flight environment sanity validator."""
    print("\n[PRE-FLIGHT] Auditing required infrastructure services...")

    # 1. Audit Neo4j Connection
    if not verify_neo4j_connectivity(NEO4J_URI):
        pytest.exit(
            f"\n❌ ENVIRONMENT FAILURE: Cannot link to Neo4j instance at {NEO4J_URI}.\n"
            f"Please verify your database service or container is active locally.\n",
            returncode=1
        )

    # 2. Audit Ollama Server Connection
    if not verify_ollama_connectivity(OLLAMA_BASE_URL):
        pytest.exit(
            f"\n❌ ENVIRONMENT FAILURE: Cannot communicate with Ollama service at {OLLAMA_BASE_URL}.\n"
            f"Please run `ollama serve` to boot up the endpoint.\n",
            returncode=1
        )

    # 3. Audit Target LLM Availability
    if LLM_PROVIDER == "ollama":
        missing_models = [m for m in MODELS_TO_TEST if not verify_ollama_model_pulled(OLLAMA_BASE_URL, m)]
        if missing_models:
            pytest.exit(
                f"\n❌ The following models are not pulled in Ollama: {missing_models}\n"
                f"Please run `ollama pull <model>` for missing models.\n",
                returncode=1
            )
    else:
        print(f"[INFO] Skipping OLLAMA model verification for {LLM_PROVIDER} provider")

    print("[PRE-FLIGHT] Environment checks healthy. Launching framework test grid.\n")


@pytest.fixture(scope="session")
def data_epoch() -> date:
    """Fetches the seed dataset epoch from Neo4j once per functional test session."""
    async def _load() -> date:
        client = await Neo4jClient.create(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
        try:
            return await fetch_data_epoch(client)
        finally:
            await client.close()

    epoch = asyncio.run(_load())
    print(f"\n[PRE-FLIGHT] Resolved Neo4j dataset epoch: {epoch.isoformat()} ({epoch.strftime('%A')})")
    return epoch


@pytest.fixture(scope="session", autouse=True)
def cleanup_ollama_models_at_session_end():
    """
    Session teardown fixture that guarantees all resident LLMs
    (the last tested runner model and the semantic validator model)
    are evicted from VRAM upon test completion.
    """
    # 1. Setup: Runs before the test session begins
    yield

    # 2. Teardown: Runs after all test suites and scenarios complete

    from tests.function.test_runner import unload_model, get_active_model

    print("\n" + "=" * 80)
    print(" [TEARDOWN] Evicting active test runner & validator models from VRAM...")
    print("=" * 80)

    async def _evict_all():
        # Models to evict
        models_to_evict = set()

        # (a) The last active model tracked by test_runner.py
        last_active = get_active_model()
        if last_active:
            models_to_evict.add(last_active)

        # (b) The semantic validator model if configured/used
        validator_model = SEMANTIC_VALIDATOR_MODEL or DEFAULT_OLLAMA_MODEL
        if validator_model:
            models_to_evict.add(validator_model)

        # Evict each model
        for model in models_to_evict:
            await unload_model(model, provider=LLM_PROVIDER, base_url=OLLAMA_BASE_URL)

    try:
        # Run asynchronous unload call within teardown
        asyncio.run(_evict_all())
    except Exception as exc:
        print(f"[TEARDOWN WARN] Error unloading models: {exc}")


def pytest_generate_tests(metafunc):
    """
    Scans mapped scenario directories for YAML files, parses them,
    and injects them into tests requesting the mapped fixture.
    """
    print(f"\nDEBUG: Pytest targets: {metafunc.config.args}")
    print(f"\nDEBUG: Full option dict: {metafunc.config.option}")

    # 1. Parametrize Models
    if "model_name" in metafunc.fixturenames:
        metafunc.parametrize("model_name", MODELS_TO_TEST)

    # 2. Map fixture names to their respective scenario directories
    scenario_mappings = {
        "dynamic_scenario_data": SCENARIOS_DIR,
        "playbook_scenario_data": PLAYBOOK_SCENARIOS_DIR
    }

    # 3. Parametrize YAML Scenarios dynamically based on the requested fixture
    for fixture_name, target_dir in scenario_mappings.items():
        if fixture_name in metafunc.fixturenames:
            # Ensure directory exists so glob doesn't fail
            if not target_dir.exists():
                target_dir.mkdir(parents=True, exist_ok=True)

            raw_files = list(target_dir.glob("*.yaml")) + list(target_dir.glob("*.yml"))
            yaml_files = sorted(raw_files, key=lambda p: p.name)

            argvalues = []
            ids = []

            for file_path in yaml_files:
                with open(file_path, "r") as f:
                    raw_data = yaml.safe_load(f) or {}

                for scenario_key, data in raw_data.items():
                    processed_steps = build_steps_from_yaml(data["steps"])
                    scenario_payload = {
                        "username": data["username"],
                        "steps": processed_steps,
                        "freeze_time": data.get("freeze_time"),
                    }
                    argvalues.append(scenario_payload)
                    ids.append(f"{file_path.stem}-{scenario_key}")

            metafunc.parametrize(fixture_name, argvalues, ids=ids)


# noinspection PyUnusedLocal
@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()

    if report.when == "call":
        item._show_stdout_call_passed = report.passed
    if (item.config.getoption("--show-passed-stdout") and report.when == "teardown"
            and report.passed and getattr(item, "_show_stdout_call_passed", False)):
        terminal = item.config.pluginmanager.getplugin("terminalreporter")
        if terminal:
            for title, content in report.sections:
                if title in ("Captured stdout setup", "Captured stdout call", "Captured stdout teardown"):
                    terminal.write(f"\n--- {item.nodeid}: {title} ---\n{content}")

    # We only want to process the data when the main test execution phase finishes
    if report.when == "call":

        # Extract the dictionary you attached in the test function
        results = getattr(item, "results", None)

        if results:
            # noinspection PyUnresolvedReferences
            results["pytest_status"] = report.outcome

            # Append the dictionary to the JSONL file safely
            with open(RESULTS_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(results) + "\n")



