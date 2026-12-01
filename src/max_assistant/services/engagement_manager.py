# Copyright (c) 2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from max_assistant.events.bus import (
    TOPIC_CHAT_TURN_COMPLETED,
    TOPIC_USER_ENGAGEMENT_IDLE,
)
from max_assistant.services.playbook_service import PlaybookService

logger = logging.getLogger(__name__)


class EngagementManager:
    """Coordinates attention-aware delivery of daily playbook items, check-ins, and wake-up routines."""

    ROOM_ENTRY_SETTLE_SECONDS = 5.0

    def __init__(
        self,
        event_bus,
        session_mgr,
        db_client,
        notification_router,
        playbook_service: Optional[PlaybookService] = None,
    ):
        self.event_bus = event_bus
        self.session_mgr = session_mgr
        self.db_client = db_client
        self.notification_router = notification_router
        self.playbook_service = playbook_service

        self.event_bus.subscribe("state.sleep", self.on_sleep_state_change)
        self.event_bus.subscribe("presence.*", self.on_presence_change)
        self.event_bus.subscribe(TOPIC_CHAT_TURN_COMPLETED, self.on_chat_turn_completed)
        self.event_bus.subscribe(TOPIC_USER_ENGAGEMENT_IDLE, self.on_user_idle)

        self._briefing_delivered_today: Dict[str, str] = {}

    async def on_sleep_state_change(self, _topic: str, data: dict):
        state = data.get("state")
        raw_user_id = data.get("user_id")

        if state == "awake" and raw_user_id:
            user_id = str(raw_user_id)
            now = datetime.now()
            today = now.date().isoformat()
            if self._briefing_delivered_today.get(user_id) == today:
                return  # Already briefed today

            # Fetch today's playbook summary
            query = """
            MATCH (u:User {id: $user_id})-[:HAS_PLAYBOOK]->(p:Playbook {date: $date})
            RETURN p.morning_summary AS summary
            """
            res = await self.db_client.execute_query(query, {"user_id": user_id, "date": today})
            records = res.get("data", [])

            summary = records[0].get("summary") if records else None

            # Boot catch-up: synthesize today's playbook if service started after the 5:30 AM cron window
            if not summary and self.playbook_service is not None:
                playbook = await self.playbook_service.get_or_create_playbook(
                    user_id=user_id, current_dt=now
                )
                if playbook and playbook.morning_summary:
                    summary = playbook.morning_summary

            if summary:
                self._briefing_delivered_today[user_id] = today
                payload = {
                    "type": "WAKE_UP_BRIEFING",
                    "text": (
                        "PROACTIVE PROMPT DIRECTIVE: The resident just woke up. "
                        "Deliver a calm, warm morning greeting in 2-3 short sentences using this summary. "
                        f"Do NOT call any tools. Summary: {summary}"
                    ),
                }
                await self._broadcast(user_id, payload)

    async def on_presence_change(self, _topic: str, data: dict):
        """Triggers post-meal or room-entry check-ins when the resident enters their room."""
        if data.get("state") != "occupied":
            return

        raw_user_id = data.get("user_id")
        if not raw_user_id:
            return
        user_id = str(raw_user_id)

        # Allow a brief settle delay once the room sensor trips
        await asyncio.sleep(self.ROOM_ENTRY_SETTLE_SECONDS)

        if not self.notification_router.is_user_in_active_turn(user_id):
            await self._evaluate_checkin_prompt(
                user_id, allowed_triggers=("ROOM_ENTRY", "ANY_BREAKPOINT")
            )

    async def on_chat_turn_completed(self, _topic: str, data: dict):
        """Deliver opportunistic prompts after a user finishes their active chat."""
        if data.get("is_background"):
            return

        raw_user_id = data.get("user_id")
        if not raw_user_id:
            return
        user_id = str(raw_user_id)

        # Slight delay to ensure conversation is truly idle
        await asyncio.sleep(3.0)

        if not self.notification_router.is_user_in_active_turn(user_id):
            await self._evaluate_opportunistic_prompt(user_id)

    async def on_user_idle(self, _topic: str, data: dict):
        """Triggered when the user is present but bored/idle for an extended period."""
        raw_user_id = data.get("user_id")
        if not raw_user_id:
            return
        user_id = str(raw_user_id)

        if self.notification_router.is_user_in_active_turn(user_id):
            return

        if not await self._is_user_available(user_id):
            return

        # Prioritize an active IDLE / ANY_BREAKPOINT check-in before general enrichment items
        delivered = await self._evaluate_checkin_prompt(
            user_id,
            allowed_triggers=("IDLE", "ANY_BREAKPOINT"),
            check_availability=False,
        )
        if not delivered:
            await self._evaluate_opportunistic_prompt(user_id, check_availability=False)

    async def _is_user_available(self, user_id: str) -> bool:
        """Verifies the resident is currently present and awake."""
        state_query = """
        MATCH (u:User {id: $user_id})
        RETURN coalesce(u.presence, 'present') AS presence, coalesce(u.sleep_state, 'awake') AS sleep_state
        """
        state_res = await self.db_client.execute_query(state_query, {"user_id": user_id})
        if not state_res.get("data"):
            logger.info(
                f"No presence or sleep_state found for user {user_id}, skipping proactive prompt"
            )
            return False

        u_state = state_res["data"][0]
        if u_state["presence"] != "present" or u_state["sleep_state"] != "awake":
            logger.info(
                f"User {user_id} has state presence = {u_state['presence']} and sleep_state = "
                f"{u_state['sleep_state']}, skipping proactive prompt"
            )
            return False

        return True

    async def _evaluate_checkin_prompt(
        self,
        user_id: str,
        allowed_triggers: tuple[str, ...],
        check_availability: bool = True,
    ) -> bool:
        """Evaluates and delivers an active CHECKIN PlaybookItem if within its validity window."""
        if check_availability and not await self._is_user_available(user_id):
            return False

        now = datetime.now()
        today = now.date().isoformat()

        # language=Cypher
        query = """
        MATCH (u:User {id: $user_id})-[:HAS_PLAYBOOK]->(p:Playbook {date: $date})-[:HAS_ITEM]->(pi:PlaybookItem)
        WHERE pi.status = 'QUEUED'
          AND pi.category = 'CHECKIN'
        RETURN properties(pi) AS item
        ORDER BY coalesce(pi.event_time, '23:59') ASC, pi.priority DESC
        """
        res = await self.db_client.execute_query(query, {"user_id": user_id, "date": today})
        records = res.get("data", [])

        selected_item: Optional[Dict[str, Any]] = None
        expired_ids: List[str] = []

        for row in records:
            item = row["item"]
            trigger_cond = str(item.get("trigger_condition") or "ANY_BREAKPOINT")
            event_time = item.get("event_time")

            if event_time:
                start_dt = PlaybookService.resolve_event_datetime(now.date(), str(event_time))
                if start_dt is not None:
                    validity = int(item.get("validity_minutes") or 90)
                    expiry_dt = start_dt + timedelta(minutes=validity)
                    if expiry_dt <= now:
                        expired_ids.append(item["id"])
                        continue
                    if start_dt > now:
                        continue

            if trigger_cond not in allowed_triggers:
                continue

            selected_item = item
            break

        if expired_ids:
            await self.db_client.execute_query(
                "MATCH (pi:PlaybookItem) WHERE pi.id IN $ids SET pi.status = 'EXPIRED', pi.updated_at = datetime($now)",
                {"ids": expired_ids, "now": now.isoformat()},
            )

        if selected_item is None:
            return False

        await self.db_client.execute_query(
            "MATCH (pi:PlaybookItem {id: $id}) SET pi.status = 'PROMPTED', pi.updated_at = datetime($now)",
            {"id": selected_item["id"], "now": now.isoformat()},
        )

        next_activity_note, suggestion_note = await self._build_checkin_context(
            user_id=user_id,
            now=now,
            suggest_activities=bool(selected_item.get("suggest_activities", True)),
        )

        meal_title = selected_item.get("linked_source_id")
        if meal_title:
            question_clause = f"1. Warmly ask how {meal_title} was."
        else:
            question_clause = (
                f"1. Warmly check in with this goal: {selected_item.get('summary', selected_item['title'])}."
            )

        follow_up_parts: List[str] = []
        if next_activity_note:
            follow_up_parts.append(f"gently remind them about {next_activity_note}")
        if suggestion_note:
            follow_up_parts.append(f"optionally ask if they would like to {suggestion_note}")
        elif not follow_up_parts:
            follow_up_parts.append("optionally ask if they would like to relax or watch some TV")

        follow_up_clause = "2. In the second sentence, " + " and ".join(follow_up_parts) + "."

        directive = (
            f"PROACTIVE PROMPT DIRECTIVE: The resident just settled in for a check-in. "
            f"In 2 short, warm sentences suitable for dementia care:\n"
            f"{question_clause}\n"
            f"{follow_up_clause}\n"
            f"Do NOT call any tools right now—wait for their reply. "
            f"[Internal metadata for next turn only—do not say aloud: "
            f"item_id='{selected_item['id']}', title='{selected_item['title']}']"
        )

        payload = {
            "type": "PLAYBOOK_CHECKIN",
            "item_id": selected_item["id"],
            "text": directive,
        }
        await self._broadcast(user_id, payload)
        return True

    async def _build_checkin_context(
        self,
        user_id: str,
        now: datetime,
        suggest_activities: bool,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Fetches the next upcoming event and at most one optional enrichment suggestion."""
        if self.playbook_service is None:
            return None, None

        _, remaining = await self.playbook_service.get_remaining_items(user_id, now)
        next_activity: Optional[str] = None
        suggestion: Optional[str] = None

        for item in remaining:
            if item.category == "CHECKIN":
                continue
            if (
                next_activity is None
                and item.event_time
                and item.category in ("REQUIRED", "MEDICATION", "MEAL", "OPTIONAL_ACTIVITY")
                and item.status in ("SCHEDULED", "ACCEPTED")
            ):
                next_activity = f"their upcoming {item.title} at {item.event_time}"
            elif (
                suggest_activities
                and suggestion is None
                and item.status == "QUEUED"
                and item.category in ("FAMILY_MESSAGE", "FAMILY_NEWS", "OPTIONAL_ACTIVITY")
            ):
                if item.category == "FAMILY_MESSAGE":
                    sender = item.sender or "family"
                    suggestion = f"hear a recent message from {sender}"
                elif item.category == "FAMILY_NEWS":
                    suggestion = f"hear a quick family update ({item.title})"
                else:
                    time_hint = f" at {item.event_time}" if item.event_time else ""
                    suggestion = f"join {item.title}{time_hint}"

        return next_activity, suggestion

    async def _evaluate_opportunistic_prompt(
            self,
            user_id: str,
            check_availability: bool = True,
            ):
        """Pops the highest priority queued engagement item from the Playbook."""
        logger.info(f"Evaluating opportunistic prompt for user {user_id}")
        if check_availability and not await self._is_user_available(user_id):
            return

        now = datetime.now()
        today = now.date().isoformat()

        # Fetch candidate queued items ordered by priority
        query = """
        MATCH (u:User {id: $user_id})-[:HAS_PLAYBOOK]->(p:Playbook {date: $date})-[:HAS_ITEM]->(pi:PlaybookItem)
        WHERE pi.status = 'QUEUED'
          AND pi.category IN ['OPTIONAL_ACTIVITY', 'FAMILY_MESSAGE', 'FAMILY_NEWS']
        RETURN properties(pi) AS item
        ORDER BY pi.priority DESC, coalesce(pi.event_time, '23:59') ASC
        """
        res = await self.db_client.execute_query(query, {"user_id": user_id, "date": today})
        records = res.get("data", [])

        selected_item: Optional[Dict[str, Any]] = None
        expired_ids = []

        for row in records:
            item = row["item"]
            if item["category"] == "OPTIONAL_ACTIVITY" and item.get("event_time"):
                event_dt = PlaybookService.resolve_event_datetime(now.date(), str(item["event_time"]))
                if event_dt is not None:
                    lead_minutes = (
                        item.get("lead_minutes") if item.get("lead_minutes") is not None else 15
                    )
                    due_dt = event_dt - timedelta(minutes=lead_minutes)
                    if due_dt <= now:
                        expired_ids.append(item["id"])
                        continue
            selected_item = item
            break

        if expired_ids:
            await self.db_client.execute_query(
                "MATCH (pi:PlaybookItem) WHERE pi.id IN $ids SET pi.status = 'EXPIRED', pi.updated_at = datetime($now)",
                {"ids": expired_ids, "now": now.isoformat()},
            )

        if selected_item is None:
            logger.info(f"No playbook item found for user {user_id}, skipping opportunistic prompt")
            return

        await self.db_client.execute_query(
            "MATCH (pi:PlaybookItem {id: $id}) SET pi.status = 'PROMPTED', pi.updated_at = datetime($now)",
            {"id": selected_item["id"], "now": now.isoformat()},
        )

        directive = ""

        if selected_item["category"] == "OPTIONAL_ACTIVITY":
            directive = (
                f"PROACTIVE PROMPT DIRECTIVE: The resident is currently idle. "
                f"In 1-2 warm, simple sentences, ask if they would like to attend "
                f"'{selected_item['title']}' and if they want a reminder set. "
                f"Do NOT call any tools right now—wait for their reply. "
                f"[Internal metadata for next turn only—do not say aloud: item_id='{selected_item['id']}']"
            )
        elif selected_item["category"] == "FAMILY_MESSAGE":
            directive = (
                f"PROACTIVE PROMPT DIRECTIVE: Share this family message warmly "
                f"in 1-2 sentences: {selected_item.get('sender', 'Family')} wrote '{selected_item['summary']}'. "
                f"Do NOT call any tools."
            )
        elif selected_item["category"] == "FAMILY_NEWS":
            directive = (
                f"PROACTIVE PROMPT DIRECTIVE: Share this family update warmly "
                f"in 1-2 sentences to spark light conversation: '{selected_item['summary']}'. "
                f"Do NOT call any tools."
            )

        if directive:
            payload = {
                "type": "PLAYBOOK_PROMPT",
                "item_id": selected_item["id"],
                "text": directive,
            }
            await self._broadcast(user_id, payload)

    async def _broadcast(self, user_id: str, payload: dict):
        active_agents = self.session_mgr.get_agents(user_id)
        for agent in active_agents:
            if agent.connection_manager:
                await agent.connection_manager.submit_external_event(payload)