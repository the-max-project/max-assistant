import asyncio
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from max_assistant.scripts import load_data
from max_assistant.utils.clock import AppClock
from tests.function import test_runner
from tests.function.time_utils import fetch_data_epoch, resolve_date_expr
from tests.function.validators import build_steps_from_yaml


class TestResolveEpoch:
    @pytest.mark.parametrize(
        "ref_date, expected_monday",
        [
            (date(2026, 12, 14), date(2026, 12, 14)),  # Monday -> same day
            (date(2026, 12, 15), date(2026, 12, 21)),  # Tuesday -> next Monday
            (date(2026, 12, 16), date(2026, 12, 21)),  # Wednesday -> next Monday
            (date(2026, 12, 17), date(2026, 12, 21)),  # Thursday -> next Monday
            (date(2026, 12, 18), date(2026, 12, 21)),  # Friday -> next Monday
            (date(2026, 12, 19), date(2026, 12, 21)),  # Saturday -> next Monday
            (date(2026, 12, 20), date(2026, 12, 21)),  # Sunday -> next Monday
        ],
    )
    def test_snaps_to_next_monday_on_or_after_reference(self, ref_date, expected_monday):
        resolved = load_data.resolve_epoch(None, reference_date=ref_date)
        assert resolved == expected_monday
        assert resolved.weekday() == 0
        assert resolved >= ref_date

    def test_explicit_epoch_override_is_preserved(self):
        assert load_data.resolve_epoch("2026-11-01") == date(2026, 11, 1)

    def test_invalid_epoch_raises_value_error(self):
        with pytest.raises(ValueError):
            load_data.resolve_epoch("not-a-date")


class TestLoadDataHelpers:
    @pytest.mark.asyncio
    async def test_write_dataset_meta_passes_epoch_and_baseline(self):
        client = MagicMock()
        client.execute_query = AsyncMock(return_value={"data": [{"epoch": "2026-12-21"}]})

        await load_data.write_dataset_meta(client, epoch=date(2026, 12, 21))

        client.execute_query.assert_awaited_once()
        query, params = client.execute_query.await_args.args
        assert "DatasetMeta" in query
        assert params == {"epoch": "2026-12-21", "baseline_date": load_data.BASELINE_DATE}

    @pytest.mark.asyncio
    async def test_process_nodes_passes_epoch_param(self, tmp_path, monkeypatch):
        csv_file = tmp_path / "sample.csv"
        csv_file.write_text("id,date,title\n1,2025-11-03,Doctor Checkup\n", encoding="utf-8")
        monkeypatch.setattr(load_data, "DATA_DIR", tmp_path)

        client = MagicMock()
        client.execute_query = AsyncMock(return_value={"data": [{"count": 1}]})
        nodes = [
            {
                "name": "Appointments",
                "constraints": None,
                "filename": "sample.csv",
                "query": "UNWIND $data AS row RETURN count(*) AS count",
            }
        ]

        await load_data.process_nodes(client, nodes, epoch=date(2026, 12, 21))

        _, params = client.execute_query.await_args.args
        assert params["epoch"] == "2026-12-21"
        assert len(params["data"]) == 1

    def test_strip_internal_schema_labels(self):
        raw = {
            "node_labels": ["Appointment", "DatasetMeta", "Playbook", "User"],
            "node_properties": {
                "Appointment": ["date (DATE)"],
                "DatasetMeta": ["epoch (DATE)"],
                "User": ["id (STRING)"],
            },
            "relationship_structure": [
                "(:Day)-[:HAS_APPOINTMENT]->(:Appointment)",
                "(:User)-[:HAS_PLAYBOOK]->(:Playbook)",
            ],
        }
        cleaned = load_data._strip_internal_schema_labels(raw)
        assert cleaned["node_labels"] == ["Appointment", "User"]
        assert set(cleaned["node_properties"].keys()) == {"Appointment", "User"}
        assert cleaned["relationship_structure"] == ["(:Day)-[:HAS_APPOINTMENT]->(:Appointment)"]

    def test_nodes_yaml_appointments_uses_epoch_and_indays(self):
        with open(load_data.NODE_CONFIG_FILE, "r", encoding="utf-8") as f:
            nodes = yaml.safe_load(f)
        appt_node = next(n for n in nodes if n["name"] == "Appointments")
        assert "date($epoch)" in appt_node["query"]
        assert "duration.inDays(date('2025-11-03'), date(row.date))" in appt_node["query"]


class TestFetchDataEpoch:
    @pytest.mark.asyncio
    async def test_reads_epoch_from_dataset_meta(self):
        client = MagicMock()
        client.execute_query = AsyncMock(return_value={"data": [{"epoch": "2026-12-21"}]})

        result = await fetch_data_epoch(client)

        assert result == date(2026, 12, 21)
        assert client.execute_query.await_count == 1
        assert "DatasetMeta" in client.execute_query.await_args.args[0]

    @pytest.mark.asyncio
    async def test_falls_back_to_appointment_id_1(self):
        client = MagicMock()
        client.execute_query = AsyncMock(
            side_effect=[
                {"data": []},
                {"data": [{"epoch": "2026-12-21"}]},
            ]
        )

        result = await fetch_data_epoch(client)

        assert result == date(2026, 12, 21)
        assert client.execute_query.await_count == 2

    @pytest.mark.asyncio
    async def test_raises_when_no_epoch_found(self):
        client = MagicMock()
        client.execute_query = AsyncMock(side_effect=[{"data": []}, {"data": []}])

        with pytest.raises(RuntimeError, match="DatasetMeta"):
            await fetch_data_epoch(client)


class TestResolveDateExpr:
    def test_resolves_epoch_tokens(self):
        epoch = date(2026, 12, 21)  # Monday
        assert resolve_date_expr("{epoch} 08:00:00", epoch=epoch) == "2026-12-21 08:00:00"
        assert resolve_date_expr("{epoch+6d} 08:00:00", epoch=epoch) == "2026-12-27 08:00:00"
        assert resolve_date_expr("{epoch+7d} 08:00:00", epoch=epoch) == "2026-12-28 08:00:00"
        assert resolve_date_expr("{epoch-1d} 08:00:00", epoch=epoch) == "2026-12-20 08:00:00"

    def test_resolves_time_only_with_base_date(self):
        base = date(2026, 12, 28)
        assert resolve_date_expr("09:30:00", base_date=base) == "2026-12-28 09:30:00"
        assert resolve_date_expr("9:30:00", base_date=base) == "2026-12-28 9:30:00"
        assert resolve_date_expr("11:46", base_date=base) == "2026-12-28 11:46"

    def test_passthrough_for_full_timestamp(self):
        assert resolve_date_expr("2026-11-08 08:00:00") == "2026-11-08 08:00:00"

    def test_errors_on_missing_context_or_malformed_token(self):
        with pytest.raises(ValueError, match="no dataset epoch"):
            resolve_date_expr("{epoch+7d} 08:00:00")
        with pytest.raises(ValueError, match="Invalid epoch expression"):
            resolve_date_expr("{epoch+foo} 08:00:00", epoch=date(2026, 12, 21))
        with pytest.raises(ValueError, match="base_date"):
            resolve_date_expr("09:30:00")


class TestRunnerTimeResolution:
    @pytest.mark.asyncio
    async def test_advance_time_resolves_time_only_and_epoch_tokens(self, monkeypatch):
        scheduler = SimpleNamespace(start=AsyncMock(), stop=AsyncMock(), wake=MagicMock())
        agent = MagicMock()
        agent.get_thread_id.return_value = "thread"
        db = MagicMock()
        db.close = AsyncMock()
        ready = asyncio.Event()
        ready.set()
        services = SimpleNamespace(
            event_bus=MagicMock(),
            db_client=db,
            reasoning_engine=object(),
            llm_ready_event=ready,
            time_scheduler=scheduler,
        )
        monkeypatch.setattr(test_runner.AppServices, "create", AsyncMock(return_value=services))
        monkeypatch.setattr(test_runner, "Agent", MagicMock(return_value=agent))
        monkeypatch.setattr(
            test_runner,
            "PersonTools",
            lambda _db: SimpleNamespace(
                get_user_info_internal=AsyncMock(return_value={"user": {"id": "user-1"}, "location": None})
            ),
        )
        monkeypatch.setattr(test_runner.session_manager, "register", MagicMock())
        monkeypatch.setattr(test_runner.session_manager, "unregister", MagicMock())

        sim_clock = AppClock()
        sim_clock.set(datetime(2026, 12, 28, 8, 15, 0), scale=0.0)
        recorded_times: list[datetime] = []
        sim_clock.add_listener(lambda: recorded_times.append(sim_clock.now()))

        steps = build_steps_from_yaml([
            {"advance_time": {"minutes": 15, "settle_time": 0}},
            {"advance_time": {"to": "09:30:00", "settle_time": 0}},
            {"advance_time": {"to": "{epoch+7d} 11:46:00", "settle_time": 0}},
        ])
        req = SimpleNamespace(
            node=SimpleNamespace(name="scenario"),
            config=SimpleNamespace(getoption=MagicMock(return_value=False)),
        )

        await test_runner.execute_scenario_workflow(
            "Margaret.Miller",
            steps,
            "model",
            req,
            results={},
            frozen_time=sim_clock,
            data_epoch=date(2026, 12, 21),
        )

        assert recorded_times == [
            datetime(2026, 12, 28, 8, 30, 0),
            datetime(2026, 12, 28, 9, 30, 0),
            datetime(2026, 12, 28, 11, 46, 0),
        ]


class TestPlaybookScenarioYamlAlignment:
    def test_playbook_scenarios_use_epoch_and_match_target_weekdays(self):
        scenarios_dir = (
            Path(__file__).resolve().parents[1] / "function" / "playbook_scenarios"
        )
        monday_epoch = date(2026, 12, 21)
        assert monday_epoch.weekday() == 0

        yaml_files = sorted(scenarios_dir.glob("*.yaml"))
        assert len(yaml_files) >= 2

        scenario_names = []
        for path in yaml_files:
            content = path.read_text(encoding="utf-8")
            assert "2026-11-08" not in content, f"Hardcoded date found in {path.name}"
            data = yaml.safe_load(content)
            for name, cfg in data.items():
                scenario_names.append(name)
                resolved_freeze = resolve_date_expr(cfg["freeze_time"], epoch=monday_epoch)
                frozen_dt = datetime.fromisoformat(resolved_freeze)
                if name.endswith("_Sunday"):
                    assert frozen_dt.weekday() == 6, f"{name} should land on Sunday, got {frozen_dt}"
                elif name.endswith("_Monday"):
                    assert frozen_dt.weekday() == 0, f"{name} should land on Monday, got {frozen_dt}"

                # Ensure every step parses cleanly and every `advance_time.to` resolves cleanly
                steps = build_steps_from_yaml(cfg["steps"])
                for step in steps:
                    if "advance_time" in step and "to" in step["advance_time"]:
                        resolved_to = resolve_date_expr(
                            step["advance_time"]["to"],
                            epoch=monday_epoch,
                            base_date=frozen_dt.date(),
                        )
                        datetime.fromisoformat(resolved_to)

        assert "Playbook_E2E_Flow_Sunday" in scenario_names
        assert "Playbook_E2E_Flow_Monday" in scenario_names
        assert "Playbook_Opt_In_Survives_Schedule_Query_Sunday" in scenario_names
        assert "Playbook_Opt_In_Survives_Schedule_Query_Monday" in scenario_names
