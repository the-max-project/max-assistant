# Copyright (c) 2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
Shared helpers for reading the seed dataset epoch from Neo4j and resolving
relative date/time expressions (`{epoch}`, `{epoch+Nd}`, time-only strings).
Used by functional tests, simulated demo clock startup, and dev control APIs.
"""
from datetime import date, timedelta
import re
from typing import Optional

from max_assistant.clients.neo4j_client import Neo4jClient

_EPOCH_TOKEN_RE = re.compile(r"\{epoch(?:(?P<sign>[+-])(?P<days>\d+)d)?\}")
_TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")


async def fetch_data_epoch(db_client: Neo4jClient) -> date:
    """
    Reads the seed dataset epoch from Neo4j `:DatasetMeta`.
    Falls back to `:Appointment {id: '1'}` for databases loaded before `:DatasetMeta`.
    """
    meta_res = await db_client.execute_query(
        "MATCH (m:DatasetMeta {id: 'seed'}) RETURN toString(m.epoch) AS epoch LIMIT 1",
        {},
    )
    meta_rows = meta_res.get("data", []) if isinstance(meta_res, dict) else []
    if meta_rows and meta_rows[0].get("epoch"):
        return date.fromisoformat(str(meta_rows[0]["epoch"])[:10])

    appt_res = await db_client.execute_query(
        "MATCH (a:Appointment {id: '1'}) RETURN toString(a.date) AS epoch LIMIT 1",
        {},
    )
    appt_rows = appt_res.get("data", []) if isinstance(appt_res, dict) else []
    if appt_rows and appt_rows[0].get("epoch"):
        return date.fromisoformat(str(appt_rows[0]["epoch"])[:10])

    raise RuntimeError(
        "Could not determine dataset epoch from Neo4j (no :DatasetMeta {id: 'seed'} "
        "or :Appointment {id: '1'} found). Run `python -m max_assistant.scripts.load_data` first."
    )


def resolve_date_expr(
    value: str,
    epoch: Optional[date] = None,
    base_date: Optional[date] = None,
) -> str:
    """
    Resolves dynamic date/time expressions:
      - `{epoch}`, `{epoch+7d}`, `{epoch-1d}` -> ISO YYYY-MM-DD relative to `epoch`
      - Time-only strings like `09:30:00` or `9:30:00` -> `<base_date> <time>`
      - Plain full date/time strings -> returned unchanged
    """
    text = str(value).strip()

    if "{epoch" in text:
        if epoch is None:
            raise ValueError(
                f"Cannot resolve '{text}' because no dataset epoch was provided."
            )

        def _replace(match: re.Match) -> str:
            sign = match.group("sign")
            days_str = match.group("days")
            offset = 0
            if sign and days_str:
                offset = int(days_str) * (1 if sign == "+" else -1)
            return (epoch + timedelta(days=offset)).isoformat()

        text = _EPOCH_TOKEN_RE.sub(_replace, text)
        if "{epoch" in text:
            raise ValueError(
                f"Invalid epoch expression in '{value}'. Expected {{epoch}}, {{epoch+Nd}}, or {{epoch-Nd}}."
            )

    if _TIME_ONLY_RE.match(text):
        if base_date is None:
            raise ValueError(
                f"Cannot resolve time-only value '{text}' without a base_date."
            )
        return f"{base_date.isoformat()} {text}"

    return text
