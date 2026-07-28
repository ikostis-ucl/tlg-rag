from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from json import loads
from typing import Any

import psycopg

from app.kg_generation.utils import validate_sql_identifier


@dataclass(frozen=True)
class QueryRecord:
    query: str
    answer: str
    query_timestamp: str | None
    vector_ids: tuple[str, ...] = field(default_factory=tuple)
    gold_relevant_evidence: tuple[str, ...] = field(default_factory=tuple)


def _as_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _extract_query_items(data: dict[str, Any]) -> list[tuple[str, str | None]]:
    direct_query = _as_string(data.get("query")) or _as_string(data.get("question"))
    direct_answer = _as_string(data.get("answer"))
    if direct_query:
        return [(direct_query, direct_answer)]

    nested_keys = ["queries", "generated_queries", "qa_pairs", "generated_qas", "generated_qa"]
    out: list[tuple[str, str | None]] = []
    for key in nested_keys:
        payload = data.get(key)
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, dict):
                continue
            query = _as_string(item.get("query")) or _as_string(item.get("question"))
            if not query:
                continue
            answer = _as_string(item.get("answer"))
            out.append((query, answer))
    return out


def _extract_timestamp(data: dict[str, Any]) -> str | None:
    for key in ("query_timestamp", "last_modified_time", "published_at", "timestamp", "cutting_date"):
        value = _as_string(data.get(key))
        if value:
            return value
    return None


def _extract_gold_relevant_evidence(data: dict[str, Any]) -> tuple[str, ...]:
    for key in ("gold_relevant_evidence", "relevant_evidence", "supporting_facts", "supporting_evidence"):
        value = data.get(key)
        if isinstance(value, list):
            texts = tuple(item.strip() for item in value if isinstance(item, str) and item.strip())
            if texts:
                return texts
        if isinstance(value, str) and value.strip():
            return (value.strip(),)
    return tuple()


def _extract_source_timestamp(data: dict[str, Any]) -> str | None:
    # ConMM source metadata stores the meeting timestamp at the chunk level.
    value = _as_string(data.get("published_at"))
    return value


_PUBLISHED_AT_RE = re.compile(r"Published at:\s*([^\.\n]+)", re.IGNORECASE)


def _extract_timestamp_from_evidence_text(evidence_text: str | None) -> str | None:
    if not isinstance(evidence_text, str):
        return None
    match = _PUBLISHED_AT_RE.search(evidence_text)
    if not match:
        return None
    return match.group(1).strip() or None


class QueryFeeder:
    def __init__(self, connection_string: str, collection_name: str) -> None:
        self.connection_string = connection_string
        self.collection_name = validate_sql_identifier(collection_name, "collection_name")

    def get_queries(
            self,
            limit: int | None = None,
            random_order: bool = False,
            deduplicate: bool = True,
    ) -> list[QueryRecord]:
        meta_table = f"{self.collection_name}_metadata"
        vec_table = self.collection_name
        query = (
            f"SELECT m.vector_id::text, m.data, v.text AS evidence_text"
            f" FROM {meta_table} m"
            f" LEFT JOIN {vec_table} v ON m.vector_id = v.id"
            f" ORDER BY m.id"
        )
        params: tuple[Any, ...] = tuple()

        grouped: dict[tuple[str, str | None], dict[str, Any]] = {}
        records: list[QueryRecord] = []
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                rows = cur.fetchall()

        source_timestamp_by_vector_id: dict[str, str] = {}
        parsed_rows: list[tuple[str | None, dict[str, Any], str | None, str | None, tuple[str, ...], list[tuple[str, str | None]]]] = []

        for vector_id, data, evidence_text in rows:
            parsed = data
            if isinstance(parsed, str):
                parsed = loads(parsed)
            if not isinstance(parsed, dict):
                continue

            evidence_timestamp = _extract_timestamp_from_evidence_text(evidence_text)
            timestamp = _extract_timestamp(parsed) or evidence_timestamp
            gold = _extract_gold_relevant_evidence(parsed)
            if not gold and isinstance(evidence_text, str) and evidence_text.strip():
                gold = (evidence_text.strip(),)
            query_items = _extract_query_items(parsed)

            if not query_items and vector_id:
                source_ts = _extract_source_timestamp(parsed) or evidence_timestamp
                if source_ts:
                    source_timestamp_by_vector_id[vector_id] = source_ts

            parsed_rows.append((vector_id, parsed, evidence_text, timestamp, gold, query_items))

        for vector_id, _parsed, _evidence_text, timestamp, gold, query_items in parsed_rows:
            effective_timestamp = timestamp or source_timestamp_by_vector_id.get(vector_id or "")
            for question, answer in query_items:
                if not deduplicate:
                    vector_ids = (vector_id,) if vector_id else tuple()
                    records.append(
                        QueryRecord(
                            query=question,
                            answer=answer or "",
                            query_timestamp=effective_timestamp,
                            vector_ids=vector_ids,
                            gold_relevant_evidence=gold,
                        )
                    )
                    continue

                key = (question, effective_timestamp)
                bucket = grouped.setdefault(
                    key,
                    {
                        "query": question,
                        "answer": answer or "",
                        "query_timestamp": effective_timestamp,
                        "vector_ids": set(),
                        "gold_relevant_evidence": set(),
                    },
                )
                if answer and not bucket["answer"]:
                    bucket["answer"] = answer
                if vector_id:
                    bucket["vector_ids"].add(vector_id)
                if gold:
                    bucket["gold_relevant_evidence"].update(gold)

        if deduplicate:
            records = [
                QueryRecord(
                    query=item["query"],
                    answer=item["answer"],
                    query_timestamp=item["query_timestamp"],
                    vector_ids=tuple(sorted(item["vector_ids"])),
                    gold_relevant_evidence=tuple(sorted(item["gold_relevant_evidence"])),
                )
                for item in grouped.values()
            ]

        if random_order:
            random.shuffle(records)

        if limit is not None:
            records = records[:max(0, limit)]

        return records
