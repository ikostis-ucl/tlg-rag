"""Lightweight AGE Cypher read-only query engine for inference-time graph traversal."""
from __future__ import annotations

import json
from typing import Any

import psycopg
from psycopg import sql

from app.kg_generation.utils import validate_sql_identifier


class AgeQueryEngine:
    """Executes read-only Cypher queries against an Apache AGE graph.

    Each call to ``execute`` opens and closes its own connection so that the
    engine object is stateless and safe to share across steps.
    """

    def __init__(self, connection_string: str, graph_name: str) -> None:
        self.connection_string = connection_string
        self.graph_name = validate_sql_identifier(graph_name, "graph_name")

    def execute(self, cypher_query: str, projection: str) -> list[tuple[Any, ...]]:
        """Run a Cypher query and return all result rows as plain tuples."""
        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("LOAD 'age'")
                cur.execute('SET search_path = ag_catalog, "$user", public')
                statement = sql.SQL(
                    "SELECT * FROM cypher({graph}, {query}) AS ({projection})"
                ).format(
                    graph=sql.Literal(self.graph_name),
                    query=sql.SQL(self._dollar_quote(cypher_query)),
                    projection=sql.SQL(projection),
                )
                cur.execute(statement)
                return cur.fetchall()

    @staticmethod
    def _dollar_quote(value: str) -> str:
        tag = "kg"
        while f"${tag}$" in value:
            tag += "q"
        return f"${tag}${value}${tag}$"

    @staticmethod
    def parse_scalar(value: object) -> object:
        """Unwrap an AGE agtype string to its Python equivalent."""
        if value is None:
            return None
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value.strip())
        except Exception:
            return value
