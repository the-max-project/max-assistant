import asyncio
import csv
from datetime import date, timedelta
import yaml
import json
from argparse import ArgumentParser

from max_assistant.scripts.local_config import init_environment, SCRIPT_DIR
from max_assistant.clients.neo4j_client import Neo4jClient


# --- Configuration ---
DATA_DIR = SCRIPT_DIR / "../../../csv_data"
CONSTRAINTS_FILE = DATA_DIR / "constraints.yaml"
NODE_CONFIG_FILE = DATA_DIR / "nodes.yaml"
RELATIONSHIP_CONFIG_FILE = DATA_DIR / "relationships.yaml"
BASELINE_DATE = "2025-11-03"  # Monday: date of Appointment id=1 in appointments.csv
INTERNAL_SCHEMA_LABELS = {"DatasetMeta", "Playbook", "PlaybookItem", "Task"}


def resolve_epoch(epoch_arg: str | None = None, reference_date: date | None = None) -> date:
    """
    Resolves the dataset epoch date.
    - If `epoch_arg` is provided (YYYY-MM-DD), parses and returns that exact date.
    - Otherwise snaps `reference_date` (default: local today) to the next Monday
      on or after it so all shifted appointments stay on Monday (matching appointments.csv)
      and at or after today.
    """
    if epoch_arg:
        return date.fromisoformat(epoch_arg)
    ref = reference_date or date.today()
    days_until_monday = (7 - ref.weekday()) % 7
    return ref + timedelta(days=days_until_monday)


def _strip_internal_schema_labels(schema_data: dict) -> dict:
    """Removes internal operational/metadata labels before exporting the domain schema."""
    filtered = dict(schema_data)
    if isinstance(filtered.get("node_labels"), list):
        filtered["node_labels"] = [
            lbl for lbl in filtered["node_labels"] if lbl not in INTERNAL_SCHEMA_LABELS
        ]
    if isinstance(filtered.get("node_properties"), dict):
        filtered["node_properties"] = {
            k: v for k, v in filtered["node_properties"].items() if k not in INTERNAL_SCHEMA_LABELS
        }
    if isinstance(filtered.get("relationship_structure"), list):
        filtered["relationship_structure"] = [
            rel for rel in filtered["relationship_structure"]
            if not any(f"(:{lbl})" in rel for lbl in INTERNAL_SCHEMA_LABELS)
        ]
    return filtered


def print_banner(text):
    BANNER = "*" * (len(text) + 8)
    print(f"{BANNER}\n*** {text:} ***\n{BANNER}")


async def run_query(client: Neo4jClient, query, params=None):
    """Helper to run a query using the async Neo4jClient."""
    try:
        result_dict = await client.execute_query(query, params)

        if "error" in result_dict:
            print(f"Error running query:\n{query}\nParams: {params}\n{result_dict.get('message')}")
            return None

        return result_dict.get("data", [])

    except Exception as e:
        print(f"Error running query:\n{query}\nParams: {params}\n{e}")
        return None


async def clear_database(client: Neo4jClient):
    """Wipes all nodes and relationships from the database. Be careful!"""
    print("    Clearing database ...", end='')
    await run_query(client, "MATCH (n) DETACH DELETE n")
    await run_query(client, "CALL apoc.schema.assert({}, {})")
    print(" Database cleared.✔")


def process_csv_file(file_path):
    """
    Reads a CSV file and loads it into a list of dictionaries.
    (This function is I/O bound, no async needed)
    """
    data = []
    with open(file_path, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned_row = {k: (v if v != "" else None) for k, v in row.items()}
            data.append(cleaned_row)
    return data


async def process_constraints(client: Neo4jClient, constraints):
    print_banner("Processing Constraints")
    for c in constraints:
        print(f"    Constraint = {c}")
        await run_query(client, c)


async def process_nodes(client: Neo4jClient, nodes, epoch: date | None = None):
    print_banner("Processing Nodes")
    resolved_epoch = epoch or resolve_epoch()
    for node in nodes:
        print(f"    Loading {node['name']} ...", end='')

        if node['constraints']:
            print(" Creating constraints...", end='')
            for c in node['constraints']:
                await run_query(client, c)

        if node['filename']:
            try:
                file_path = DATA_DIR / node['filename']
                data_batch = process_csv_file(file_path)

                if data_batch:
                    r = await run_query(
                        client,
                        node['query'],
                        {'data': data_batch, 'epoch': resolved_epoch.isoformat()},
                    )

                    if r is None:
                        print(f"    Query failed for node {node['name']}.❌")
                    elif len(r) == 0:
                        print(f"    No summary returned for node {node['name']}.❌")
                    else:
                        node_count = r[0]['count']
                        flag_char = '✔' if node_count == len(data_batch) else '❌'
                        print(f" Processed {len(data_batch)} rows - created {node_count} nodes .{flag_char}")
                else:
                    print(f" No data found in {node['name']}.❌")

            except Exception as e:
                print(f"      !!! FAILED loading node: {node['name']} !!!❌")
                print(f"      Error: {e}\n")


async def process_relationships(client: Neo4jClient, relationships):
    print_banner("Processing Relationships")

    for rel in relationships:
        print(f"    Loading {rel['name']} ... ", end='')
        file_path = DATA_DIR / rel['filename']
        rel_data = process_csv_file(file_path)

        if rel_data:
            r = await run_query(client, rel['query'], {'data': rel_data})

            if r is None:
                print(f"    Query failed for relationship {rel['name']}.❌")
            elif len(r) == 0:
                print(f"    No summary returned for {rel['name']}.❌")
            else:
                rel_count = r[0]['count']
                flag_char = '✔' if rel_count == len(rel_data) else '❌'
                print(f"Processed {len(rel_data)} rows, wrote {rel_count} relationships.{flag_char}")
        else:
            print(f"    No data found in {rel['name']}.❌")


async def write_dataset_meta(client: Neo4jClient, epoch: date, baseline_date: str = BASELINE_DATE):
    """Persists the dataset epoch metadata node in Neo4j for tests and demo tooling."""
    print_banner("Writing Dataset Metadata")
    # language=Cypher
    query = """
    MERGE (m:DatasetMeta {id: 'seed'})
    SET m.epoch = date($epoch),
        m.baseline_date = date($baseline_date),
        m.loaded_at = datetime()
    RETURN toString(m.epoch) AS epoch
    """
    r = await run_query(client, query, {"epoch": epoch.isoformat(), "baseline_date": baseline_date})
    if r and len(r) > 0:
        print(f"    Recorded DatasetMeta epoch = {r[0]['epoch']} ({epoch.strftime('%A')}) ✔")
    else:
        print("    Failed to record DatasetMeta epoch. ❌")


async def main():
    parser = ArgumentParser(description="Load data into Neo4j and optionally export schema.")
    parser.add_argument(
        '--schema-file',
        type=str,
        help='If provided, export the DB schema to this file path *after* data loading.'
    )
    parser.add_argument(
        '--epoch',
        type=str,
        default=None,
        help='Optional ISO date (YYYY-MM-DD) for the dataset epoch. Defaults to the next Monday on or after today.'
    )
    args = parser.parse_args()

    init_environment(True)
    from max_assistant.config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD

    epoch = resolve_epoch(args.epoch)

    client = await Neo4jClient.create(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)

    print_banner(f"Data Loading Starting! (epoch={epoch.isoformat()} {epoch.strftime('%A')})")
    await clear_database(client)

    with open(CONSTRAINTS_FILE, 'r') as f:
        constraints = yaml.safe_load(f)
        await process_constraints(client, constraints)

    with open(NODE_CONFIG_FILE, 'r') as f:
        nodes = yaml.safe_load(f)
        await process_nodes(client, nodes, epoch=epoch)

    with open(RELATIONSHIP_CONFIG_FILE, 'r') as f:
        relationships = yaml.safe_load(f)
        await process_relationships(client, relationships)

    await write_dataset_meta(client, epoch=epoch)

    print_banner("Data Loading Complete!")

    if args.schema_file:
        print_banner("Exporting Schema!")
        print(f"    Exporting schema to: {args.schema_file}")

        schema_json_string = await client.get_schema_internal()

        schema_data = None
        if schema_json_string:
            try:
                schema_data = json.loads(schema_json_string)
                if isinstance(schema_data, dict) and "error" in schema_data:
                    print(f"Could not export schema, error from client: {schema_data.get('message')} ❌")
                    schema_data = None
            except json.JSONDecodeError:
                print(f"Could not parse schema from client: {schema_json_string} ❌")
                schema_data = None

        if schema_data:
            try:
                cleaned_schema = _strip_internal_schema_labels(schema_data)
                with open(args.schema_file, 'w', encoding='utf-8') as f:
                    json.dump(cleaned_schema, f, ensure_ascii=False, indent=4)
                print(f"   Successfully wrote schema ✔")
            except Exception as e:
                print(f"Error writing schema to file:❌\n    Error: {e}")
        else:
            print("Could not export schema, data was empty or invalid.❌")

    await client.close()


if __name__ == "__main__":
    asyncio.run(main())