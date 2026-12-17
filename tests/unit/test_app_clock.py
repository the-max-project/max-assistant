import asyncio
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from max_assistant.dev_controls import apply_demo_clock_startup, create_dev_router
from max_assistant.scripts import demo_clock
from max_assistant.services.time_scheduler import PersistentTimeScheduler
from max_assistant.utils.clock import AppClock, app_clock
from max_assistant.utils.datetime_utils import current_datetime


class TestAppClockCore:
    def test_default_clock_is_realtime(self):
        clock = AppClock()
        assert clock.is_simulated is False
        assert clock.scale == 1.0
        assert clock.scaled_delay(12.5) == 12.5

    def test_set_and_advance_with_epoch_and_time_only(self):
        clock = AppClock()
        epoch = date(2026, 12, 21)  # Monday
        notified = []
        clock.add_listener(lambda: notified.append(clock.now()))

        dt = clock.set("{epoch+7d} 08:00:00", scale=0.0, epoch=epoch)
        assert dt == datetime(2026, 12, 28, 8, 0, 0)
        assert clock.is_simulated is True
        assert clock.now() == datetime(2026, 12, 28, 8, 0, 0)
        assert clock.timestamp() == pytest.approx(dt.timestamp())

        dt2 = clock.advance(minutes=15)
        assert dt2 == datetime(2026, 12, 28, 8, 15, 0)

        dt3 = clock.advance(to="9:30:00")
        assert dt3 == datetime(2026, 12, 28, 9, 30, 0)

        dt4 = clock.advance(to="{epoch+6d} 11:46:00", epoch=epoch)
        assert dt4 == datetime(2026, 12, 27, 11, 46, 0)
        assert len(notified) == 4

    def test_scale_pause_fast_forward_and_validation(self):
        clock = AppClock()
        clock.set(datetime(2026, 12, 28, 8, 0, 0), scale=0.0)
        assert clock.scaled_delay(30.0) is None

        clock.set_scale(60.0)
        assert clock.scale == 60.0
        assert clock.scaled_delay(60.0) == pytest.approx(1.0)
        assert clock.scaled_delay(0.5, min_delay=0.05) == pytest.approx(0.05)

        with pytest.raises(ValueError, match="scale"):
            clock.set_scale(-1.0)
        with pytest.raises(ValueError, match="scale"):
            clock.set(datetime(2026, 12, 28, 8, 0, 0), scale=-2.0)

    def test_reset_restores_realtime_mode(self):
        clock = AppClock()
        clock.set(datetime(2020, 1, 1, 0, 0, 0), scale=0.0)
        assert clock.is_simulated is True

        clock.reset()
        assert clock.is_simulated is False
        assert clock.scale == 1.0
        assert abs((clock.now() - datetime.now()).total_seconds()) < 2.0

    def test_override_restores_previous_state_on_exception(self):
        clock = AppClock()
        assert clock.is_simulated is False
        with pytest.raises(RuntimeError):
            with clock.override(datetime(2026, 12, 28, 10, 30, 0)):
                assert clock.now() == datetime(2026, 12, 28, 10, 30, 0)
                raise RuntimeError("boom")
        assert clock.is_simulated is False

    def test_current_datetime_reads_app_clock(self):
        with app_clock.override(datetime(2026, 12, 28, 14, 5, 0)):
            info = current_datetime()
        assert info == {
            "ISODateTime": "2026-12-28T14:05",
            "Day": 1,  # Monday
            "Month": "December",
            "Year": 2026,
        }


class TestSchedulerWithAppClock:
    @pytest.mark.asyncio
    async def test_clock_advance_wakes_cron_and_reminder_loops(self):
        clock = AppClock()
        clock.set(datetime(2026, 12, 28, 5, 0, 0), scale=0.0)

        db = MagicMock()
        db.execute_query = AsyncMock(
            side_effect=[
                {"data": []},  # _hydrate_from_neo4j
                {"data": [{"presence": "present", "sleep_state": "awake"}]},  # _get_user_state
                {"data": [{"id": "task-1"}]},  # _set_task_status
            ]
        )
        bus = MagicMock()
        bus.publish = AsyncMock()

        scheduler = PersistentTimeScheduler(db_client=db, event_bus=bus, clock=clock)
        await scheduler.start()
        try:
            due_dt = datetime(2026, 12, 28, 8, 45, 0)
            exp_dt = datetime(2026, 12, 28, 9, 30, 0)
            await scheduler.schedule(
                task_id="task-1",
                user_id="1",
                text="Breakfast is at 9:00 AM",
                due_epoch=due_dt.timestamp(),
                expires_epoch=exp_dt.timestamp(),
                can_wake_user=False,
            )
            await asyncio.sleep(0.05)
            bus.publish.assert_not_called()

            # Jump past 05:30 cron -> triggers playbook.generate immediately
            clock.advance(to="05:35:00")
            await asyncio.sleep(0.05)
            bus.publish.assert_any_await(
                "playbook.generate",
                {"date": "2026-12-28", "trigger": "daily_cron"},
            )

            # Jump to 08:50 -> triggers Breakfast reminder immediately
            clock.advance(to="08:50:00")
            await asyncio.sleep(0.05)
            bus.publish.assert_any_await(
                "task.due",
                {
                    "task_id": "task-1",
                    "user_id": "1",
                    "text": "Breakfast is at 9:00 AM",
                },
            )
        finally:
            await scheduler.stop()
            assert scheduler._on_clock_changed not in clock._listeners


class TestDevControlsApi:
    @staticmethod
    def _build_test_app(clock: AppClock, epoch_str: str = "2026-12-21"):
        app = FastAPI()
        db = MagicMock()
        db.execute_query = AsyncMock(return_value={"data": [{"epoch": epoch_str}]})
        bus = MagicMock()
        bus.publish = AsyncMock()
        app.state.app_services = SimpleNamespace(db_client=db, event_bus=bus)
        app.include_router(create_dev_router(clock=clock))
        return app, db, bus

    def test_clock_endpoints_lifecycle(self):
        clock = AppClock()
        app, _, _ = self._build_test_app(clock, epoch_str="2026-12-21")
        client = TestClient(app)

        r = client.get("/dev/clock")
        assert r.status_code == 200
        assert r.json()["simulated"] is False
        assert r.json()["dataset_epoch"] == "2026-12-21"

        r = client.post("/dev/clock/set", json={"to": "{epoch+7d} 08:00:00", "scale": 0.0})
        assert r.status_code == 200
        body = r.json()
        assert body["simulated"] is True
        assert body["now"] == "2026-12-28 08:00:00"
        assert body["weekday"] == "Monday"
        assert body["scale"] == 0.0

        r = client.post("/dev/clock/advance", json={"minutes": 15})
        assert r.status_code == 200
        assert r.json()["now"] == "2026-12-28 08:15:00"

        r = client.post("/dev/clock/advance", json={"to": "09:30:00"})
        assert r.status_code == 200
        assert r.json()["now"] == "2026-12-28 09:30:00"

        r = client.post("/dev/clock/scale", json={"scale": 60.0})
        assert r.status_code == 200
        assert r.json()["scale"] == 60.0

        r = client.post("/dev/clock/reset")
        assert r.status_code == 200
        assert r.json()["simulated"] is False

    def test_invalid_clock_expression_returns_400(self):
        clock = AppClock()
        app, _, _ = self._build_test_app(clock)
        client = TestClient(app)

        r = client.post("/dev/clock/set", json={"to": "{epoch+bad} 08:00:00"})
        assert r.status_code == 400

    def test_inject_event_resolves_username_and_publishes(self, monkeypatch):
        clock = AppClock()
        app, _, bus = self._build_test_app(clock)
        monkeypatch.setattr(
            "max_assistant.dev_controls.PersonTools",
            lambda _db: SimpleNamespace(
                get_user_info_internal=AsyncMock(return_value={"user": {"id": "1"}})
            ),
        )
        client = TestClient(app)

        r = client.post(
            "/dev/events",
            json={"topic": "state.sleep", "payload": {"state": "awake", "username": "Margaret.Miller"}},
        )
        assert r.status_code == 200
        assert r.json() == {
            "published": True,
            "topic": "state.sleep",
            "payload": {"state": "awake", "user_id": "1"},
        }
        bus.publish.assert_awaited_once_with("state.sleep", {"state": "awake", "user_id": "1"})

    @pytest.mark.asyncio
    async def test_apply_demo_clock_startup_resolves_epoch(self):
        clock = AppClock()
        db = MagicMock()
        db.execute_query = AsyncMock(return_value={"data": [{"epoch": "2026-12-21"}]})

        dt = await apply_demo_clock_startup(
            db_client=db,
            start_time="{epoch+7d} 08:00:00",
            scale=0.0,
            clock=clock,
        )
        assert dt == datetime(2026, 12, 28, 8, 0, 0)
        assert clock.is_simulated is True
        assert clock.scale == 0.0

    def test_demo_clock_cli_parser(self):
        parser = demo_clock.build_parser()
        args = parser.parse_args(["set", "{epoch+7d} 08:00:00", "--scale", "0"])
        assert args.command == "set"
        assert args.to == "{epoch+7d} 08:00:00"
        assert args.scale == 0.0

        args = parser.parse_args(["advance", "--minutes", "15"])
        assert args.command == "advance"
        assert args.minutes == 15.0
