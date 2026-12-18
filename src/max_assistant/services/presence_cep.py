# Copyright (c) 2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
Threaded synthetic sensor worker for presence debouncing, multi-sensor sequence correlation,
and sleep/wake state inference.
Loads sequential trigger rules from a configuration file (YAML/JSON) anchored to the project root.
Supports both 4-part (home/{room}/sensor/{type}) and 5-part (home/{room}/sensor/{type}/{name}) topics.
"""
import asyncio
import json
import logging
import threading
from typing import Any, Dict, List, Optional
import aiomqtt

from max_assistant.utils.clock import app_clock
from max_assistant.utils.path_utils import resolve_project_path

try:
    import yaml
except ImportError:
    yaml = None

logger = logging.getLogger(__name__)


class PresenceCEPWorker:
    """Threaded synthetic sensor worker for presence debouncing, sequence matching, and sleep tracking."""

    def __init__(
            self,
            broker_host: str = "127.0.0.1",
            broker_port: int = 1883,
            config_path: str = "cep_config.yaml",
            sleep_inactivity_seconds: float = 1800.0,
            sleep_start_hour: int = 22,
            sleep_end_hour: int = 7,
    ):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.config_path = resolve_project_path(config_path)

        # Sleep detection configuration
        self.sleep_inactivity_seconds = sleep_inactivity_seconds
        self.sleep_start_hour = sleep_start_hour
        self.sleep_end_hour = sleep_end_hour

        self._rules: List[Dict[str, Any]] = []
        self._sensor_history: List[Dict[str, Any]] = []
        self._last_published_state: Dict[str, str] = {}

        # Sleep state tracking
        self._sleep_state: str = "awake"
        self._last_sleep_activity: float = app_clock.timestamp()
        self._last_active_user_id: str = "default_user"

        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._async_stop_event: Optional[asyncio.Event] = None
        self._stop_event = threading.Event()

        self._load_config()

    def _load_config(self):
        """Loads CEP sequence rules and optional sleep thresholds from a YAML or JSON file."""
        if not self.config_path.exists():
            logger.warning(
                f"CEP config '{self.config_path}' not found. Falling back to default single-room door/pir heuristic."
            )
            self._rules = [{
                "name": "default_room_exit",
                "room": "main",
                "target_state": "vacated",
                "window_seconds": 15,
                "sequence": [
                    {"room": "main", "sensor": "door", "state": "closed"},
                    {"room": "main", "sensor": "pir", "state": "inactive"}
                ]
            }]
            return

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                if self.config_path.suffix.lower() in (".yaml", ".yml") and yaml:
                    data = yaml.safe_load(f) or {}
                else:
                    data = json.load(f)
                self._rules = data.get("rules", [])

                sleep_cfg = data.get("sleep", {})
                if sleep_cfg:
                    self.sleep_inactivity_seconds = float(
                        sleep_cfg.get("inactivity_seconds", self.sleep_inactivity_seconds)
                    )
                    self.sleep_start_hour = int(sleep_cfg.get("start_hour", self.sleep_start_hour))
                    self.sleep_end_hour = int(sleep_cfg.get("end_hour", self.sleep_end_hour))

                logger.info(f"PresenceCEPWorker: Loaded {len(self._rules)} sequence rules from '{self.config_path}'.")
        except Exception as e:
            logger.error(f"PresenceCEPWorker: Error loading config file '{self.config_path}': {e}", exc_info=True)

    def start(self):
        """Starts the CEP worker in a dedicated background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        thread = threading.Thread(target=self._run_thread, daemon=True, name="PresenceCEPThread")
        thread.start()
        self._thread = thread
        logger.info("PresenceCEPWorker: Background thread started.")

    def stop(self, timeout: float = 2.0):
        """Signals the CEP worker thread to stop and joins the thread."""
        self._stop_event.set()
        if self._loop is not None and self._async_stop_event is not None and not self._loop.is_closed():
            stop_evt = self._async_stop_event
            self._loop.call_soon_threadsafe(stop_evt.set)

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
        logger.info("PresenceCEPWorker: Background thread stopped.")

    def _run_thread(self):
        """Creates an independent asyncio loop for the background thread."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._async_stop_event = asyncio.Event()
        try:
            loop.run_until_complete(self._listen_and_synthesize())
        finally:
            loop.close()
            self._loop = None
            self._async_stop_event = None

    async def _listen_and_synthesize(self):
        """Main listening loop subscribing to raw hardware telemetry."""
        async_stop_event = self._async_stop_event
        if async_stop_event is None:
            async_stop_event = asyncio.Event()
            self._async_stop_event = async_stop_event

        if self._stop_event.is_set():
            async_stop_event.set()

        stop_task = asyncio.create_task(async_stop_event.wait())

        async def _next_message(iterator):
            return await anext(iterator)

        try:
            while not self._stop_event.is_set():
                sleep_task: Optional[asyncio.Task] = None
                try:
                    async with aiomqtt.Client(self.broker_host, port=self.broker_port) as client:
                        await client.subscribe("home/+/sensor/#")
                        logger.info("PresenceCEPWorker: Subscribed to raw sensors.")
                        sleep_task = asyncio.create_task(self._sleep_monitor_loop(client, async_stop_event))
                        messages = aiter(client.messages)
                        msg_task = asyncio.create_task(_next_message(messages))
                        try:
                            while not self._stop_event.is_set():
                                done, _ = await asyncio.wait(
                                    {msg_task, stop_task},
                                    return_when=asyncio.FIRST_COMPLETED
                                )
                                if stop_task in done:
                                    break
                                message = msg_task.result()
                                await self._process_raw_sensor(client, message)
                                msg_task = asyncio.create_task(_next_message(messages))
                        finally:
                            if not msg_task.done():
                                msg_task.cancel()

                except StopAsyncIteration:
                    break
                except aiomqtt.MqttError as e:
                    if self._stop_event.is_set():
                        break
                    logger.warning(f"PresenceCEPWorker: Broker disconnected: {e}. Retrying in 5s...")
                    await asyncio.sleep(5)
                except Exception as e:
                    if self._stop_event.is_set():
                        break
                    logger.error(f"PresenceCEPWorker: Loop error: {e}", exc_info=True)
                    await asyncio.sleep(2)
                finally:
                    if sleep_task is not None and not sleep_task.done():
                        sleep_task.cancel()
        finally:
            if not stop_task.done():
                stop_task.cancel()

    async def _sleep_monitor_loop(self, client: aiomqtt.Client, stop_event: asyncio.Event):
        """Periodically checks for sustained nighttime inactivity to infer sleep onset."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=60.0)
                break
            except asyncio.TimeoutError:
                await self._evaluate_sleep_onset(client, app_clock.timestamp())

    async def _evaluate_sleep_onset(self, client: aiomqtt.Client, now: float):
        """Transitions sleep state to 'asleep' if resident is occupied in room with sustained night inactivity."""
        if self._sleep_state == "asleep":
            return

        # Only infer sleep if the resident is not known to have vacated the room
        room_state = self._last_published_state.get("main") or self._last_published_state.get("bedroom")
        if room_state == "vacated":
            return

        current_hour = app_clock.now().hour
        if self.sleep_start_hour > self.sleep_end_hour:
            is_night_window = current_hour >= self.sleep_start_hour or current_hour < self.sleep_end_hour
        else:
            is_night_window = self.sleep_start_hour <= current_hour < self.sleep_end_hour

        if is_night_window and (now - self._last_sleep_activity) >= self.sleep_inactivity_seconds:
            await self._publish_sleep_state(client, "asleep", self._last_active_user_id, now)

    async def _publish_sleep_state(self, client: aiomqtt.Client, new_state: str, user_id: str, timestamp: float):
        if self._sleep_state == new_state:
            return
        self._sleep_state = new_state
        synthetic_topic = "max/state/sleep"
        payload = json.dumps({
            "state": new_state,
            "user_id": user_id,
            "timestamp": timestamp,
        })
        await client.publish(synthetic_topic, payload)
        logger.info(f"PresenceCEPWorker: Published synthetic event -> {synthetic_topic}: {new_state}")

    async def _process_raw_sensor(self, client: aiomqtt.Client, message):
        """Parses incoming MQTT sensor telemetry and evaluates sequence & wake triggers."""
        try:
            # Supports: home/{room}/sensor/{type} OR home/{room}/sensor/{type}/{name}
            parts = str(message.topic).split("/")
            room = parts[1]
            device_type = parts[3]
            payload = json.loads(message.payload.decode())
            state = payload.get("state")

            # Extract optional device name from 5th topic segment or payload
            device_name = parts[4] if len(parts) > 4 else (payload.get("name") or payload.get("device_name"))
        except (json.JSONDecodeError, IndexError, UnicodeDecodeError, AttributeError) as e:
            logger.debug(f"Ignoring unparseable sensor message on topic '{message.topic}': {e}")
            return

        now = app_clock.timestamp()
        user_id = payload.get("user_id", "default_user")
        self._last_active_user_id = user_id

        # Track active movement/door events for sleep & immediate wake detection
        normalized_state = str(state).lower()
        if normalized_state in ("active", "motion", "open"):
            self._last_sleep_activity = now
            if self._sleep_state == "asleep":
                await self._publish_sleep_state(client, "awake", user_id, now)

        # Add the new event to history
        self._sensor_history.append({
            "room": room,
            "sensor": device_type,
            "name": device_name,
            "state": state,
            "timestamp": now,
            "user_id": user_id
        })

        # Prune events older than 60 seconds
        self._sensor_history = [
            evt for evt in self._sensor_history
            if (now - evt["timestamp"]) <= 60
        ]

        # Only evaluate sequences after adding the new event
        await self._evaluate_sequences(client, now)

    async def _evaluate_sequences(self, client: aiomqtt.Client, current_time: float):
        """Checks if recent sensor events satisfy configured sequence steps in order."""
        # Track if any rule was successfully matched and processed to prevent duplicate processing
        rule_processed = False
        
        for rule in self._rules:
            if rule_processed:
                break
                
            sequence = rule.get("sequence", [])
            if not sequence:
                continue

            window_seconds = rule.get("window_seconds", 30)
            target_room = rule.get("room", "main")
            target_state = rule.get("target_state", "vacated")

            matched, last_user_id = self._match_sequence(sequence, window_seconds, current_time)

            if matched:
                # Deduplicate repeated triggers for the same room/state
                if self._last_published_state.get(target_room) == target_state:
                    break

                self._last_published_state[target_room] = target_state
                synthetic_topic = f"max/presence/{target_room}"
                event_payload = json.dumps({
                    "state": target_state,
                    "room": target_room,
                    "scope": rule.get("scope", "premise"),
                    "out_location": rule.get("out_location", "out"),
                    "next_room": rule.get("next_room", "hallway"),
                    "user_id": last_user_id,
                    "timestamp": current_time,
                    "trigger_rule": rule.get("name")
                })
                await client.publish(synthetic_topic, event_payload)
                logger.info(
                    f"PresenceCEPWorker: Rule '{rule.get('name')}' triggered -> {synthetic_topic}: {target_state}"
                )

                self._sensor_history.clear()
                rule_processed = True
                break

    def _match_sequence(self, sequence: List[Dict[str, Any]], max_window: float, current_time: float):
        """
        Verifies that every step in the sequence occurred in chronological order
        within max_window seconds from now.
        """
        relevant_events = [
            e for e in self._sensor_history
            if (current_time - e["timestamp"]) <= max_window
        ]

        search_idx = 0
        last_timestamp = 0.0
        last_user_id = "default_user"

        for step in sequence:
            req_room = step.get("room")
            req_sensor = step.get("sensor")
            req_name = step.get("name")
            req_state = step.get("state")

            found = False
            # Start search from the last matched position to maintain order
            for i in range(search_idx, len(relevant_events)):
                evt = relevant_events[i]
                name_matches = (req_name is None) or (evt.get("name") == req_name)

                if (
                    evt["room"] == req_room and
                    evt["sensor"] == req_sensor and
                    name_matches and
                    str(evt["state"]).lower() == str(req_state).lower() and
                    evt["timestamp"] >= last_timestamp
                ):
                    found = True
                    search_idx = i + 1
                    last_timestamp = evt["timestamp"]
                    last_user_id = evt.get("user_id", "default_user")
                    break

            if not found:
                return False, last_user_id

        return True, last_user_id