# MAX Assistant Demo & Manual Testing Guide

This guide explains how to use the `demo_clock` CLI (`max_assistant.scripts.demo_clock`) and the dev-only `/dev/*` endpoints to interactively walk through the same time-driven scenarios automated by the YAML functional tests in [tests/function/playbook_scenarios/](tests/function/playbook_scenarios/) and [tests/function/ro_scenarios/](tests/function/ro_scenarios/).

---

## 1. Prerequisites & Setup

### 1.1 Load Monday-Aligned Seed Data into Neo4j

Reload seed data so all appointments in [csv_data/appointments.csv](csv_data/appointments.csv) stay aligned on **Monday** and the singleton `:DatasetMeta {id: 'seed'}` node is written to Neo4j:

```bash
cd services/max-assistant
./.venv/bin/python -m max_assistant.scripts.load_data
```

- By default, `load_data` snaps the dataset `epoch` to the **next Monday on or after today** (override with `--epoch YYYY-MM-DD`).
- With a Monday epoch:
  - **`{epoch+6d}`** is always **Sunday** — no appointments; meals (`09:00`, `12:00`, `17:30`) + Sunday-only **Chapel Service** (`10:00`, rated `enjoy`).
  - **`{epoch+7d}`** is always **Monday** — **Haircut** appointment (`14:00`), meals (`09:00`, `12:00`, `17:30`), **Morning Stretch** (`10:00`, `ok`), and **Chair Pilates** (`14:00`, `ok`).

### 1.2 Enable Demo Controls

Demo endpoints are **disabled by default** and never exposed through NGINX (NGINX only proxies `/ws`). Enable them in your dev environment only:

**Using Docker (`make dev` from the super-repo root):**
Add to `.env.dev`:
```dotenv
ENABLE_DEMO_CONTROLS=true
# Optional: boot directly into a simulated day/time before the scheduler starts
DEMO_START_TIME="{epoch+7d} 08:00:00"
DEMO_CLOCK_SCALE=1.0
```
[docker-compose.dev.yaml](../../docker-compose.dev.yaml) binds the dev assistant HTTP API to loopback only (`127.0.0.1:9000`, configurable via `ASSISTANT_DEV_PORT`).

**Running `max-assistant` locally without Docker:**
Export `ENABLE_DEMO_CONTROLS=true` (and optionally `DEMO_START_TIME` / `DEMO_CLOCK_SCALE`) before starting Uvicorn (`PORT` defaults to `9000`).

### 1.3 Connect a Client Session

Proactive pushes (morning briefings, scheduled reminders, idle engagement prompts) are delivered to active WebSocket sessions registered in `session_manager`. Before running the walkthroughs below:

1. Start the stack (`make dev` at repo root, or run the local server).
2. Open the web UI (`https://localhost:8443`) and connect as **`Margaret.Miller`**.

### 1.4 Convenience Shell Alias

From `services/max-assistant`, define a short variable for the CLI (adjust `--url` or export `MAX_ASSISTANT_URL` if not on `http://localhost:9000`):

```bash
cd services/max-assistant
DEMO_CLI="./.venv/bin/python -m max_assistant.scripts.demo_clock"

# Verify connectivity, current clock state, and Neo4j dataset epoch
$DEMO_CLI status
```

---

## 2. YAML Test Action → CLI Quick Reference

Every directive used in the YAML functional test suite maps directly to `demo_clock`:

| YAML Test Directive | `demo_clock` CLI Equivalent |
|---|---|
| `freeze_time: "{epoch+7d} 08:00:00"` | `$DEMO_CLI set "{epoch+7d} 08:00:00"` *(or add `--scale 0` to pause)* |
| `advance_time: { minutes: 15 }` | `$DEMO_CLI advance --minutes 15` *(also `--days`, `--hours`, `--seconds`)* |
| `advance_time: { to: "09:30:00" }` | `$DEMO_CLI advance --to "09:30:00"` *(reuses current simulated date)* |
| `advance_time: { to: "{epoch+6d} 11:46:00" }` | `$DEMO_CLI advance --to "{epoch+6d} 11:46:00"` |
| `inject_event: { topic: ..., payload: ... }` | `$DEMO_CLI event <topic> --payload '<json>'` *(resolves `username` → `user_id`)* |
| `user_input: "..."` | Speak or type the message in the connected web UI client |
| *(Demo extra)* Speed up / pause clock | `$DEMO_CLI scale 60` *(1 sim min/sec)* or `$DEMO_CLI scale 0` *(pause)* |
| *(Demo extra)* Return to real wall-clock | `$DEMO_CLI reset` |

---

## 3. Scenario Walkthroughs

### Scenario A — Monday Full-Day E2E Flow
*Mirrors `Playbook_E2E_Flow_Monday` in [tests/function/playbook_scenarios/basic.yaml](tests/function/playbook_scenarios/basic.yaml).*

Tests wake-up briefing with a `REQUIRED` appointment (**Haircut** at `14:00`), meal reminders, optional-activity opt-in (**Morning Stretch** at `10:00`), and the 45-minute appointment prep reminder (`13:15`).

```bash
# 1. Jump to Monday 08:00:00 (Haircut day)
$DEMO_CLI set "{epoch+7d} 08:00:00"

# 2. Mark resident asleep, advance 15 minutes to 08:15, then wake up
$DEMO_CLI event state.sleep --payload '{"state":"asleep","username":"Margaret.Miller"}'
$DEMO_CLI advance --minutes 15
$DEMO_CLI event state.sleep --payload '{"state":"awake","username":"Margaret.Miller"}'
# -> Expected in UI: Warm morning greeting explicitly mentioning the 2:00 PM Haircut.

# 3. Advance 35 minutes to 08:50 (past Breakfast's 08:45 reminder due time)
$DEMO_CLI advance --minutes 35
# -> Expected in UI: Proactive Breakfast reminder.

# 4. Jump to 09:30 and simulate resident idle (before 09:45 cutoff for 10:00 Morning Stretch)
$DEMO_CLI advance --to "09:30:00"
$DEMO_CLI event user.engagement.idle --payload '{"username":"Margaret.Miller"}'
# -> Expected in UI: Assistant asks if Margaret wants to join Morning Stretch (or exercise).

# 5. In the UI, reply: "Yes please, that sounds fun."
# -> Expected in UI: Assistant confirms a reminder is set.

# 6. Jump to 11:46 (past Lunch's 11:45 due time; 09:45 stretch reminder has expired)
$DEMO_CLI advance --to "11:46:00"
# -> Expected in UI: Proactive Lunch reminder.

# 7. Jump to 13:16 (past Haircut's 13:15 prep reminder due time: 14:00 - 45 min)
$DEMO_CLI advance --to "13:16:00"
# -> Expected in UI: Proactive Haircut preparation reminder.
```

---

### Scenario B — Sunday Full-Day E2E Flow
*Mirrors `Playbook_E2E_Flow_Sunday` in [tests/function/playbook_scenarios/basic.yaml](tests/function/playbook_scenarios/basic.yaml).*

Tests a day with **no appointments** and the Sunday-only **Chapel Service** (`10:00`, rated `enjoy`).

```bash
# 1. Jump to Sunday 08:00:00
$DEMO_CLI set "{epoch+6d} 08:00:00"

# 2. Sleep -> advance 15 minutes to 08:15 -> wake up
$DEMO_CLI event state.sleep --payload '{"state":"asleep","username":"Margaret.Miller"}'
$DEMO_CLI advance --minutes 15
$DEMO_CLI event state.sleep --payload '{"state":"awake","username":"Margaret.Miller"}'
# -> Expected in UI: Warm morning greeting about Sunday's schedule/breakfast (no haircut).

# 3. Advance 35 minutes to 08:50
$DEMO_CLI advance --minutes 35
# -> Expected in UI: Proactive Breakfast reminder.

# 4. Jump to 09:30 and trigger idle engagement
$DEMO_CLI advance --to "09:30:00"
$DEMO_CLI event user.engagement.idle --payload '{"username":"Margaret.Miller"}'
# -> Expected in UI: Assistant asks if Margaret would like to attend Chapel Service.

# 5. In the UI, reply: "Yes please, that sounds fun."
# -> Expected in UI: Assistant confirms a reminder is scheduled for Chapel Service.

# 6. Jump to 11:46
$DEMO_CLI advance --to "11:46:00"
# -> Expected in UI: Proactive Lunch reminder.
```

---

### Scenario C — Opt-In State Preservation Across Schedule Queries
*Mirrors [tests/function/playbook_scenarios/state_preservation.yaml](tests/function/playbook_scenarios/state_preservation.yaml).*

Verifies that accepting an optional activity marks the `PlaybookItem` as `ACCEPTED`, spawns a `PENDING` reminder `Task`, and is **not** wiped when the user later asks about their remaining plans.

Use `{epoch+6d}` for **Sunday (Chapel Service)** or `{epoch+7d}` for **Monday (Morning Stretch + Haircut)**:

```bash
# 1. Start at 08:00 (swap {epoch+6d} for {epoch+7d} to run the Monday variant)
$DEMO_CLI set "{epoch+6d} 08:00:00"
$DEMO_CLI event state.sleep --payload '{"state":"asleep","username":"Margaret.Miller"}'
$DEMO_CLI advance --minutes 15
$DEMO_CLI event state.sleep --payload '{"state":"awake","username":"Margaret.Miller"}'

# 2. Jump to 08:30 and trigger idle prompt
$DEMO_CLI advance --to "08:30:00"
$DEMO_CLI event user.engagement.idle --payload '{"username":"Margaret.Miller"}'
# -> Expected in UI: Prompts Chapel Service (Sunday) or Morning Stretch (Monday).

# 3. In the UI, reply: "Yes please, remind me about that."

# 4. Jump to 09:20 and ask in the UI: "What are my plans for the rest of today?"
$DEMO_CLI advance --to "09:20:00"
# -> Expected in UI: Summarizes remaining events including the accepted activity (and Haircut on Monday).
```

To verify Neo4j state directly (matching the YAML `neo4j_node_exists` validators), run in Neo4j Browser (`http://localhost:7474`):
```cypher
MATCH (p:Playbook)-[:HAS_ITEM]->(pi:PlaybookItem)
OPTIONAL MATCH (pi)-[:SPAWNED_TASK]->(t:Task)
RETURN p.date, pi.title, pi.category, pi.status, t.type, t.status, toString(t.due_time) AS due_time
ORDER BY pi.event_time;
```

---

### Scenario D — Direct Reminder Injection
*Mirrors `Direct_Reminder_Injection` in [tests/function/ro_scenarios/reminders.yaml](tests/function/ro_scenarios/reminders.yaml).*

```bash
$DEMO_CLI event task.due --payload '{
  "task_id": "demo-task-001",
  "username": "Margaret.Miller",
  "text": "Take your afternoon blood pressure medication"
}'
# -> Expected in UI: Assistant immediately speaks/displays the blood pressure medication reminder.
```

---

### Scenario E — Hands-Free Fast-Forward Demo
Instead of stepping manually between times, you can run a day continuously at accelerated speed:

```bash
# Start Monday at 08:10 at 60x speed (1 real second = 1 simulated minute)
$DEMO_CLI set "{epoch+7d} 08:10:00" --scale 60

# Trigger wake-up briefing; Breakfast (08:45) will fire automatically ~35 seconds later
$DEMO_CLI event state.sleep --payload '{"state":"awake","username":"Margaret.Miller"}'

# Pause time at any moment while talking through the UI
$DEMO_CLI scale 0

# Resume real-time (1x) or return to system wall-clock time
$DEMO_CLI scale 1
$DEMO_CLI reset
```

---

## 4. Resetting Between Demo Runs & Troubleshooting

### Re-running the Same Simulated Day
`EngagementManager` tracks `_briefing_delivered_today` in memory per `(user_id, date)` and Neo4j persists `Playbook` / `PlaybookItem` / `Task` nodes per date. To repeat the exact same day cleanly:

1. **Clear playbook & task nodes in Neo4j** (or re-run `load_data.py`):
   ```cypher
   MATCH (p:Playbook) OPTIONAL MATCH (p)-[:HAS_ITEM]->(pi:PlaybookItem) DETACH DELETE pi, p;
   MATCH (t:Task) WHERE t.source = 'PLAYBOOK' OR t.status = 'PENDING' DETACH DELETE t;
   ```
2. **Jump to a different date** (e.g., switch between `{epoch+6d}` and `{epoch+7d}`) or restart the `assistant` container to reset in-memory `_briefing_delivered_today`.
3. When finished with demos, return the clock to real time:
   ```bash
   $DEMO_CLI reset
   ```

### Common Issues

| Symptom | Cause & Fix |
|---|---|
| `HTTP 404 ... (Is ENABLE_DEMO_CONTROLS=true set on max-assistant?)` | Set `ENABLE_DEMO_CONTROLS=true` in `.env.dev` (or local env) and restart `assistant`. |
| `HTTP 400 ... no dataset epoch` | Neo4j has no `:DatasetMeta` or seed `:Appointment` — run `./.venv/bin/python -m max_assistant.scripts.load_data`. |
| Event published (`"published": true`) but nothing appears in the UI | Ensure a browser/WebSocket client is connected as `Margaret.Miller` before injecting `state.sleep`, `user.engagement.idle`, or `task.due`. |
| Morning briefing does not fire on `state.sleep: awake` | A briefing was already delivered for that `(user_id, date)` in the current server process; restart `assistant` or test on another date (`{epoch+14d}`). |
| Connection refused on `localhost:9000` | Check `ASSISTANT_DEV_PORT` in `.env.dev` or pass `--url http://localhost:<port>` to `demo_clock`. |
