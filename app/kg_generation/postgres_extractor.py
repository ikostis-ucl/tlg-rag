from __future__ import annotations

from collections.abc import Iterator
from json import loads

import psycopg

from .contracts import EvidenceExtractor
from .models import EvidenceRecord
from .utils import validate_sql_identifier


class PostgresEvidenceExtractor(EvidenceExtractor):
    """Loads evidence chunks from the vector table `{collection_name}`."""

    def __init__(self, connection_string: str, collection_name: str) -> None:
        self.connection_string = connection_string
        self.collection_name = validate_sql_identifier(collection_name, "collection_name")

    def iter_evidence(
            self,
            batch_size: int,
            limit: int | None = None,
            skip_ids: frozenset[str] = frozenset(),
    ) -> Iterator[list[EvidenceRecord]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        table = self.collection_name
        metadata_table = f"{self.collection_name}_metadata"
        total_yielded = 0
        offset = 0

        # Build skip list once; cast to a plain list for psycopg.
        skip_list = list(skip_ids)
        where_clause = "WHERE NOT (id = ANY(%s::uuid[]))" if skip_list else ""

        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                while True:
                    remaining = None if limit is None else max(limit - total_yielded, 0)
                    if remaining == 0:
                        break

                    this_batch_size = batch_size if remaining is None else min(batch_size, remaining)

                    if skip_list:
                        cur.execute(
                            f"SELECT id::text, text FROM {table} {where_clause}"
                            f" ORDER BY id LIMIT %s OFFSET %s",
                            (skip_list, this_batch_size, offset),
                        )
                    else:
                        cur.execute(
                            f"SELECT id::text, text FROM {table} ORDER BY id LIMIT %s OFFSET %s",
                            (this_batch_size, offset),
                        )

                    rows = cur.fetchall()
                    if not rows:
                        break

                    evidence_ids = [row[0] for row in rows]
                    cur.execute(
                        f"SELECT vector_id::text, data FROM {metadata_table} WHERE vector_id = ANY(%s::uuid[])",
                        (evidence_ids,),
                    )

                    metadata_by_vector: dict[str, list[dict[str, object]]] = {}
                    for vector_id, data in cur.fetchall():
                        parsed = data
                        if isinstance(parsed, str):
                            parsed = loads(parsed)
                        if not isinstance(parsed, dict):
                            parsed = {}
                        metadata_by_vector.setdefault(vector_id, []).append(parsed)

                    batch = [
                        EvidenceRecord(
                            evidence_id=row[0],
                            text=row[1] or "",
                            metadata_rows=metadata_by_vector.get(row[0], []),
                        )
                        for row in rows
                    ]
                    yield batch

                    fetched = len(batch)
                    total_yielded += fetched
                    offset += fetched

    def count_evidence(
            self,
            limit: int | None = None,
            skip_ids: frozenset[str] = frozenset(),
    ) -> int | None:
        table = self.collection_name
        skip_list = list(skip_ids)
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                if skip_list:
                    cur.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE NOT (id = ANY(%s::uuid[]))",
                        (skip_list,),
                    )
                else:
                    cur.execute(f"SELECT COUNT(*) FROM {table}")
                row = cur.fetchone()
                if row is None:
                    return 0
                total = int(row[0])
                return total if limit is None else min(total, limit)
