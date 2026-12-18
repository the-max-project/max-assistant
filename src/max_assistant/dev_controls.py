# Copyright (c) 2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
Dev/demo control endpoints and startup helper for simulated time and event injection.
Mounted ONLY when `ENABLE_DEMO_CONTROLS=true` (disabled by default in production).
"""
from datetime import date, datetime
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from max_assistant.tools.person_tools import PersonTools
from max_assistant.utils.clock import AppClock, app_clock
from max_assistant.utils.dataset_epoch import fetch_data_epoch

logger = logging.getLogger(__name__)


class ClockSetRequest(BaseModel):
    """Jump simulated clock to an ISO timestamp, `{epoch+Nd} HH:MM:SS`, or time-only `HH:MM:SS`."""
    to: str
    scale: Optional[float] = Field(default=None, ge=0.0)


class ClockAdvanceRequest(BaseModel):
    """Advance simulated clock by a delta or jump to `to`."""
    days: float = 0.0
    hours: float = 0.0
    minutes: float = 0.0
    seconds: float = 0.0
    to: Optional[str] = None


class ClockScaleRequest(BaseModel):
    """Adjust simulated clock speed (`0.0` = paused, `1.0` = real-time, `>1.0` = fast-forward)."""
    scale: float = Field(..., ge=0.0)


class EventInjectRequest(BaseModel):
    """Inject a synthetic event onto the application's LocalEventBus during demos."""
    topic: str
    payload: Dict[str, Any] = Field(default_factory=dict)


async def _try_fetch_epoch(db_client) -> Optional[date]:
    if db_client is None:
        return None
    try:
        return await fetch_data_epoch(db_client)
    except Exception as exc:
        logger.debug(f"Could not fetch dataset epoch from Neo4j: {exc}")
        return None


async def apply_demo_clock_startup(
    db_client,
    start_time: str,
    scale: float = 1.0,
    clock: AppClock = app_clock,
) -> Optional[datetime]:
    """
    Applies `DEMO_START_TIME` / `DEMO_CLOCK_SCALE` during FastAPI lifespan startup,
    before `PersistentTimeScheduler.start()` runs.
    """
    if not start_time:
        return None
    epoch = await _try_fetch_epoch(db_client)
    dt = clock.set(start_time, scale=scale, epoch=epoch)
    logger.warning(
        f"DEMO CLOCK ACTIVE: booted at {dt.isoformat(sep=' ', timespec='seconds')} "
        f"({dt.strftime('%A')}, scale={clock.scale}x, dataset_epoch={epoch})"
    )
    return dt


def create_dev_router(clock: AppClock = app_clock) -> APIRouter:
    """Builds the `/dev` FastAPI router for interactive demo clock & event controls."""
    router = APIRouter(prefix="/dev", tags=["demo"])

    def _get_services(request: Request):
        return getattr(request.app.state, "app_services", None)

    @router.get("/clock")
    async def get_clock_status(request: Request) -> dict:
        services = _get_services(request)
        epoch = await _try_fetch_epoch(getattr(services, "db_client", None))
        return clock.status(dataset_epoch=epoch)

    @router.post("/clock/set")
    async def set_clock(req: ClockSetRequest, request: Request) -> dict:
        services = _get_services(request)
        epoch = await _try_fetch_epoch(getattr(services, "db_client", None))
        try:
            clock.set(req.to, scale=req.scale, epoch=epoch)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return clock.status(dataset_epoch=epoch)

    @router.post("/clock/advance")
    async def advance_clock(req: ClockAdvanceRequest, request: Request) -> dict:
        services = _get_services(request)
        epoch = await _try_fetch_epoch(getattr(services, "db_client", None))
        try:
            clock.advance(
                days=req.days,
                hours=req.hours,
                minutes=req.minutes,
                seconds=req.seconds,
                to=req.to,
                epoch=epoch,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return clock.status(dataset_epoch=epoch)

    @router.post("/clock/scale")
    async def scale_clock(req: ClockScaleRequest, request: Request) -> dict:
        services = _get_services(request)
        epoch = await _try_fetch_epoch(getattr(services, "db_client", None))
        try:
            clock.set_scale(req.scale)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return clock.status(dataset_epoch=epoch)

    @router.post("/clock/reset")
    async def reset_clock(request: Request) -> dict:
        services = _get_services(request)
        epoch = await _try_fetch_epoch(getattr(services, "db_client", None))
        clock.reset()
        return clock.status(dataset_epoch=epoch)

    @router.post("/events")
    async def inject_event(req: EventInjectRequest, request: Request) -> dict:
        services = _get_services(request)
        if services is None or getattr(services, "event_bus", None) is None:
            raise HTTPException(status_code=503, detail="Application services are not initialized.")

        payload = dict(req.payload)
        if "username" in payload and "user_id" not in payload and getattr(services, "db_client", None) is not None:
            username = str(payload.pop("username"))
            person_tools = PersonTools(services.db_client)
            user_data = await person_tools.get_user_info_internal(username)
            user_record = user_data.get("user") if isinstance(user_data, dict) else None
            user_id = user_record.get("id") if isinstance(user_record, dict) else None
            if not user_id:
                raise HTTPException(
                    status_code=404,
                    detail=f"Could not resolve user_id for username '{username}'.",
                )
            payload["user_id"] = str(user_id)

        await services.event_bus.publish(req.topic, payload)
        return {"published": True, "topic": req.topic, "payload": payload}

    return router
