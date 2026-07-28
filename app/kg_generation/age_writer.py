from __future__ import annotations

import json
from collections.abc import Iterable

import psycopg
from psycopg import sql

from .contracts import GraphWriter
from .models import (
    ACTOR_LABEL,
    AMENDED_BY_LABEL,
    DETAIL_LABEL,
    EventContext,
    GraphEdge,
    GraphNode,
    NodeEmbeddingRecord,
    STABLE_WITH_LABEL,
    SUPERSEDES_LABEL,
)
from .utils import quote_cypher_string, validate_sql_identifier


class AgeGraphWriter(GraphWriter):
    """Persists mapped graph records into Apache AGE (same PostgreSQL instance)."""

    def __init__(self, connection_string: str, graph_name: str, embedding_dim: int = 1024) -> None:
        self.connection_string = connection_string
        self.graph_name = validate_sql_identifier(graph_name, "graph_name")
        self.embedding_dim = max(int(embedding_dim), 1)

    def _init_age_session(self, cur: psycopg.Cursor) -> None:
        """Initialize AGE session: load extension and set search path."""
        cur.execute("CREATE EXTENSION IF NOT EXISTS age")
        cur.execute("LOAD 'age'")
        cur.execute("SET search_path = ag_catalog, \"$user\", public")

    @staticmethod
    def list_graph_names(connection_string: str) -> list[str]:
        with psycopg.connect(connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS age")
                cur.execute("LOAD 'age'")
                cur.execute("SET search_path = ag_catalog, \"$user\", public")
                cur.execute("SELECT name FROM ag_graph ORDER BY name")
                return [str(row[0]) for row in cur.fetchall() if row and row[0]]  # pragma: no cover

    def graph_exists(self) -> bool:
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                cur.execute("SELECT 1 FROM ag_graph WHERE name = %s", (self.graph_name,))
                return cur.fetchone() is not None

    def drop_graph(self) -> None:
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS age")
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                self._init_age_session(cur)
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS graph_node_embeddings (
                        graph_name text NOT NULL,
                        node_id text NOT NULL,
                        node_label text NOT NULL,
                        node_text text NOT NULL,
                        embedding_model text NOT NULL,
                        embedding vector({self.embedding_dim}) NOT NULL,
                        updated_at timestamptz NOT NULL DEFAULT now(),
                        PRIMARY KEY (graph_name, node_id, embedding_model)
                    )
                    """
                )
                cur.execute("SELECT 1 FROM ag_graph WHERE name = %s", (self.graph_name,))
                exists = cur.fetchone() is not None
                if exists:
                    cur.execute("SELECT drop_graph(%s, true)", (self.graph_name,))
                cur.execute(
                    "DELETE FROM graph_node_embeddings WHERE graph_name = %s",
                    (self.graph_name,),
                )

    def setup(self) -> None:
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS age")
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                self._init_age_session(cur)
                cur.execute("SELECT 1 FROM ag_graph WHERE name = %s", (self.graph_name,))
                exists = cur.fetchone() is not None
                if not exists:
                    cur.execute("SELECT create_graph(%s)", (self.graph_name,))

                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS graph_node_embeddings (
                        graph_name text NOT NULL,
                        node_id text NOT NULL,
                        node_label text NOT NULL,
                        node_text text NOT NULL,
                        embedding_model text NOT NULL,
                        embedding vector({self.embedding_dim}) NOT NULL,
                        updated_at timestamptz NOT NULL DEFAULT now(),
                        PRIMARY KEY (graph_name, node_id, embedding_model)
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_graph_node_embeddings_lookup
                        ON graph_node_embeddings (graph_name, embedding_model, node_label)
                    """
                )

    def upsert_node_embeddings(self, records: Iterable[NodeEmbeddingRecord]) -> int:
        batch = [record for record in records if record.node_id and record.node_label and record.embedding]
        if not batch:
            return 0

        query = """
                INSERT INTO graph_node_embeddings (graph_name,
                                                   node_id,
                                                   node_label,
                                                   node_text,
                                                   embedding_model,
                                                   embedding,
                                                   updated_at)
                VALUES (%s, %s, %s, %s, %s, %s::vector, now()) ON CONFLICT (graph_name, node_id, embedding_model)
            DO
                UPDATE SET
                    node_label = EXCLUDED.node_label,
                    node_text = EXCLUDED.node_text,
                    embedding = EXCLUDED.embedding,
                    updated_at = now() \
                """

        params = [
            (
                self.graph_name,
                record.node_id,
                record.node_label,
                record.text,
                record.embedding_model,
                self._to_vector_literal(record.embedding),
            )
            for record in batch
        ]

        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.executemany(query, params)
        return len(batch)

    def fetch_nodes_by_label(self, label: str) -> list[GraphNode]:
        safe_label = validate_sql_identifier(label, "node label")

        if safe_label == ACTOR_LABEL:
            return self._fetch_actor_nodes()
        if safe_label == DETAIL_LABEL:
            return self._fetch_detail_nodes()

        return []

    def fetch_graph_snapshot(self) -> tuple[list[GraphNode], list[GraphEdge]]:
        return self._fetch_all_nodes(), self._fetch_all_edges()

    def write(self, nodes: Iterable[GraphNode], edges: Iterable[GraphEdge]) -> tuple[int, int]:
        node_count = 0
        edge_count = 0

        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)

                for node in nodes:
                    self._merge_node(cur, node)
                    node_count += 1

                for edge in edges:
                    self._merge_edge(cur, edge)
                    edge_count += 1

        return node_count, edge_count

    def fetch_processed_evidence_ids(self) -> frozenset[str]:
        """Return original evidence IDs already ingested as EVENT nodes.

        For unsplit events ``source_evidence_id`` is absent, so ``coalesce`` falls
        back to ``e.id`` (which equals the postgres evidence row UUID).
        For split events ``source_evidence_id`` holds the original postgres UUID.
        The DISTINCT union of both covers every row that has already been processed.
        """
        query = (
            "MATCH (e:EVENT) "
            "WITH coalesce(e.source_evidence_id, e.id) AS orig_id "
            "WHERE orig_id IS NOT NULL "
            "RETURN DISTINCT orig_id"
        )
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                self._execute_cypher(cur, query, "orig_id agtype")
                result: set[str] = set()
                for row in cur.fetchall():
                    val = self._parse_agtype_scalar(row[0])
                    if isinstance(val, str) and val:
                        result.add(val)
        return frozenset(result)

    def fetch_event_contexts(self, event_ids: list[str] | None = None) -> list[EventContext]:
        events = self._fetch_event_nodes()
        if event_ids is not None:
            allowed = set(event_ids)
            events = {event_id: text for event_id, text in events.items() if event_id in allowed}

        actors_by_event = self._fetch_event_actor_links()
        details_by_event = self._fetch_event_detail_links()
        timepoint_by_event = self._fetch_event_timepoint_links()

        contexts: list[EventContext] = []
        for event_id, text in events.items():
            contexts.append(
                EventContext(
                    event_id=event_id,
                    text=text,
                    timepoint_iso=timepoint_by_event.get(event_id),
                    actor_ids=frozenset(actors_by_event.get(event_id, set())),
                    detail_ids=frozenset(details_by_event.get(event_id, set())),
                )
            )
        return contexts

    def upsert_event_edges(self, edges: Iterable[GraphEdge]) -> int:
        return self.apply_event_edge_mutations(add_edges=edges, remove_edges=[])

    def fetch_event_link_edges(self, event_ids: list[str] | None = None) -> list[GraphEdge]:
        allowed_labels = [SUPERSEDES_LABEL, AMENDED_BY_LABEL, STABLE_WITH_LABEL]
        label_list = "[" + ", ".join(quote_cypher_string(label) for label in allowed_labels) + "]"
        filters = [f"type(r) IN {label_list}"]
        if event_ids:
            ids = sorted({event_id for event_id in event_ids if event_id})
            if ids:
                id_list = "[" + ", ".join(quote_cypher_string(event_id) for event_id in ids) + "]"
                filters.append(f"a.id IN {id_list}")
                filters.append(f"b.id IN {id_list}")

        where_clause = f" WHERE {' AND '.join(filters)}" if filters else ""
        query = (
            "MATCH (a:EVENT)-[r]->(b:EVENT)"
            f"{where_clause} "
            "RETURN a.id, type(r), b.id, properties(r)"
        )
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                self._execute_cypher(
                    cur,
                    query,
                    "from_node_id agtype, edge_label agtype, to_node_id agtype, properties agtype",
                )
                return self._read_graph_edges(cur.fetchall())

    def apply_event_edge_mutations(self, add_edges: Iterable[GraphEdge], remove_edges: Iterable[GraphEdge]) -> int:
        add_batch = self._filter_event_link_edges(add_edges)
        remove_batch = self._filter_event_link_edges(remove_edges)
        add_keys = {(edge.label, edge.from_node_id, edge.to_node_id) for edge in add_batch}
        remove_batch = [
            edge for edge in remove_batch if (edge.label, edge.from_node_id, edge.to_node_id) not in add_keys
        ]
        if not add_batch and not remove_batch:
            return 0

        with psycopg.connect(self.connection_string, autocommit=False) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                for edge in remove_batch:
                    self._delete_edge(cur, edge)
                for edge in add_batch:
                    self._merge_edge(cur, edge)
            conn.commit()
        return len(add_batch)

    def _merge_node(self, cur: psycopg.Cursor, node: GraphNode) -> None:
        label = validate_sql_identifier(node.label, "node label")
        node_id = quote_cypher_string(node.node_id)
        assignments: list[str] = []
        for key, value in node.properties.items():
            safe_key = validate_sql_identifier(str(key), "property key")
            assignments.append(f"n.{safe_key} = {self._to_cypher_literal(value)}")

        set_clause = ""
        if assignments:
            set_clause = " SET " + ", ".join(assignments)

        cypher_query = f"MERGE (n:{label} {{id: {node_id}}}){set_clause}"

        self._execute_cypher(cur, cypher_query, "v agtype")

    @staticmethod
    def _to_cypher_literal(value: object) -> str:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return str(value)
        return quote_cypher_string(str(value))

    @staticmethod
    def _to_vector_literal(values: list[float]) -> str:
        return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"

    def _merge_edge(self, cur: psycopg.Cursor, edge: GraphEdge) -> None:
        label = validate_sql_identifier(edge.label, "edge label")
        from_id = quote_cypher_string(edge.from_node_id)
        to_id = quote_cypher_string(edge.to_node_id)

        cypher_query = (
            f"MATCH (a {{id: {from_id}}}), (b {{id: {to_id}}}) "
            f"MERGE (a)-[r:{label}]->(b)"
        )

        self._execute_cypher(cur, cypher_query, "v agtype")

    def _delete_edge(self, cur: psycopg.Cursor, edge: GraphEdge) -> None:
        label = validate_sql_identifier(edge.label, "edge label")
        from_id = quote_cypher_string(edge.from_node_id)
        to_id = quote_cypher_string(edge.to_node_id)

        cypher_query = (
            f"MATCH (a {{id: {from_id}}})-[r:{label}]->(b {{id: {to_id}}}) "
            "DELETE r RETURN 1"
        )
        self._execute_cypher(cur, cypher_query, "v agtype")

    def _fetch_actor_nodes(self) -> list[GraphNode]:
        query = (
            "MATCH (n:ACTOR) "
            "RETURN n.id, n.name, n.type, n.normalized_key, n.context_text"
        )
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                self._execute_cypher(
                    cur,
                    query,
                    "id agtype, name agtype, actor_type agtype, normalized_key agtype, context_text agtype",
                )
                return [
                    GraphNode(
                        label=ACTOR_LABEL,
                        node_id=self._parse_agtype_scalar(row[0]) or "",
                        properties={
                            "id": self._parse_agtype_scalar(row[0]),
                            "name": self._parse_agtype_scalar(row[1]) or "",
                            "type": self._parse_agtype_scalar(row[2]) or "other",
                            "normalized_key": self._parse_agtype_scalar(row[3]) or "",
                            "context_text": self._parse_agtype_scalar(row[4]) or "",
                        },
                    )
                    for row in cur.fetchall()
                ]

    def _fetch_all_nodes(self) -> list[GraphNode]:
        query = "MATCH (n) RETURN labels(n), properties(n)"
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                self._execute_cypher(cur, query, "labels agtype, properties agtype")

                nodes: list[GraphNode] = []
                for row in cur.fetchall():
                    raw_labels = self._parse_agtype_scalar(row[0])
                    raw_properties = self._parse_agtype_scalar(row[1])

                    labels = raw_labels if isinstance(raw_labels, list) else [raw_labels]
                    label = next((str(item) for item in labels if isinstance(item, str) and item), "NODE")
                    properties = raw_properties if isinstance(raw_properties, dict) else {}
                    node_id = properties.get("id")
                    if not isinstance(node_id, str) or not node_id:
                        continue

                    nodes.append(
                        GraphNode(
                            label=label,
                            node_id=node_id,
                            properties={str(key): value for key, value in properties.items()},
                        )
                    )

                return nodes

    def _fetch_event_nodes(self) -> dict[str, str]:
        query = "MATCH (e:EVENT) RETURN e.id, e.text"
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                self._execute_cypher(cur, query, "id agtype, text agtype")
                result: dict[str, str] = {}
                for row in cur.fetchall():
                    event_id = self._parse_agtype_scalar(row[0])
                    if not isinstance(event_id, str) or not event_id:
                        continue
                    text = self._parse_agtype_scalar(row[1])
                    result[event_id] = str(text or "")
                return result

    def _fetch_all_edges(self) -> list[GraphEdge]:
        query = "MATCH (a)-[r]->(b) RETURN a.id, type(r), b.id, properties(r)"
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                self._execute_cypher(
                    cur,
                    query,
                    "from_node_id agtype, edge_label agtype, to_node_id agtype, properties agtype",
                )

                return self._read_graph_edges(cur.fetchall())

    @staticmethod
    def _filter_event_link_edges(edges: Iterable[GraphEdge]) -> list[GraphEdge]:
        allowed_labels = {SUPERSEDES_LABEL, AMENDED_BY_LABEL, STABLE_WITH_LABEL}
        unique: dict[tuple[str, str, str], GraphEdge] = {}
        for edge in edges:
            if edge.label not in allowed_labels:
                continue
            if edge.from_node_id == edge.to_node_id:
                continue
            unique[(edge.label, edge.from_node_id, edge.to_node_id)] = edge
        return list(unique.values())

    def _read_graph_edges(self, rows: list[tuple[object, ...]]) -> list[GraphEdge]:
        edges: list[GraphEdge] = []
        for row in rows:
            from_node_id = self._parse_agtype_scalar(row[0])
            edge_label = self._parse_agtype_scalar(row[1])
            to_node_id = self._parse_agtype_scalar(row[2])
            raw_properties = self._parse_agtype_scalar(row[3])

            if not isinstance(from_node_id, str) or not from_node_id:
                continue
            if not isinstance(edge_label, str) or not edge_label:
                continue
            if not isinstance(to_node_id, str) or not to_node_id:
                continue

            properties = raw_properties if isinstance(raw_properties, dict) else {}
            edges.append(
                GraphEdge(
                    label=edge_label,
                    from_node_id=from_node_id,
                    to_node_id=to_node_id,
                    properties={str(key): value for key, value in properties.items()},
                )
            )
        return edges

    def _fetch_event_actor_links(self) -> dict[str, set[str]]:
        query = "MATCH (e:EVENT)-[:INVOLVES_ACTOR]->(a:ACTOR) RETURN e.id, a.id"
        return self._fetch_event_to_node_links(query)

    def _fetch_event_detail_links(self) -> dict[str, set[str]]:
        query = "MATCH (e:EVENT)-[:INVOLVES_DETAIL]->(d:DETAIL) RETURN e.id, d.id"
        return self._fetch_event_to_node_links(query)

    def _fetch_event_to_node_links(self, query: str) -> dict[str, set[str]]:
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                self._execute_cypher(cur, query, "event_id agtype, node_id agtype")
                result: dict[str, set[str]] = {}
                for row in cur.fetchall():
                    event_id = self._parse_agtype_scalar(row[0])
                    node_id = self._parse_agtype_scalar(row[1])
                    if not isinstance(event_id, str) or not isinstance(node_id, str):
                        continue
                    result.setdefault(event_id, set()).add(node_id)
                return result

    def _fetch_event_timepoint_links(self) -> dict[str, str]:
        query = "MATCH (e:EVENT)-[:OCCURRED_ON]->(t:TIMEPOINT) RETURN e.id, t.iso_datetime"
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                self._execute_cypher(cur, query, "event_id agtype, iso_datetime agtype")
                result: dict[str, str] = {}
                for row in cur.fetchall():
                    event_id = self._parse_agtype_scalar(row[0])
                    iso = self._parse_agtype_scalar(row[1])
                    if not isinstance(event_id, str) or not isinstance(iso, str):
                        continue
                    if event_id not in result:
                        result[event_id] = iso
                return result

    def _fetch_detail_nodes(self) -> list[GraphNode]:
        query = (
            "MATCH (n:DETAIL) "
            "RETURN n.id, n.value, n.category, n.normalized_key, n.context_text"
        )
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                self._init_age_session(cur)
                self._execute_cypher(
                    cur,
                    query,
                    "id agtype, value agtype, category agtype, normalized_key agtype, context_text agtype",
                )
                return [
                    GraphNode(
                        label=DETAIL_LABEL,
                        node_id=self._parse_agtype_scalar(row[0]) or "",
                        properties={
                            "id": self._parse_agtype_scalar(row[0]),
                            "value": self._parse_agtype_scalar(row[1]) or "",
                            "category": self._parse_agtype_scalar(row[2]) or "other",
                            "normalized_key": self._parse_agtype_scalar(row[3]) or "",
                            "context_text": self._parse_agtype_scalar(row[4]) or "",
                        },
                    )
                    for row in cur.fetchall()
                ]

    @staticmethod
    def _parse_agtype_scalar(value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            return value

        raw = value.strip()
        try:
            return json.loads(raw)
        except Exception:
            return raw

    def _execute_cypher(self, cur: psycopg.Cursor, cypher_query: str, projection: str) -> None:
        query_literal = self._to_dollar_quoted_sql(cypher_query)
        statement = sql.SQL("SELECT * FROM cypher({graph}, {query}) AS ({projection})").format(
            graph=sql.Literal(self.graph_name),
            query=sql.SQL(query_literal),
            projection=sql.SQL(projection),
        )
        cur.execute(statement)

    @staticmethod
    def _to_dollar_quoted_sql(value: str) -> str:
        tag = "kg"
        while f"${tag}$" in value:
            tag += "q"
        return f"${tag}${value}${tag}$"
