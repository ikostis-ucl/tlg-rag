from __future__ import annotations

import uuid
from abc import ABC
from datetime import datetime

from .debug_utils import debug_write
from .entity_extractor import extract_entities
from .event_splitter import split_evidence
from .models import (
    ACTOR_LABEL,
    DETAIL_LABEL,
    EVENT_LABEL,
    SAME_SUBJECT_LABEL,
    TIMEPOINT_LABEL,
    EvidenceRecord,
    GraphEdge,
    GraphNode,
)

# ── Timestamp helpers ─────────────────────────────────────────────────────────

_TIMESTAMP_FORMATS: list[tuple[str, str]] = [
    ("%Y-%m-%dT%H:%M:%S.%fZ", "second"),
    ("%Y-%m-%dT%H:%M:%SZ", "second"),
    ("%Y-%m-%dT%H:%M:%S.%f", "second"),
    ("%Y-%m-%dT%H:%M:%S", "second"),
    ("%Y-%m-%dT%H:%M", "minute"),
    ("%Y-%m-%d %H:%M:%S", "second"),
    ("%Y-%m-%d %H:%M", "minute"),
    ("%Y-%m-%d", "day"),
]


def _normalize_timestamp(val: str) -> tuple[str, str]:
    """Return (canonical_iso_str, granularity) for a raw timestamp string.

    Canonical format (used as UUID seed — must be consistent across runs):
      - day granularity   →  ``YYYY-MM-DD``
      - minute/second     →  ``YYYY-MM-DDThh:mm:ss``  (microseconds and timezone stripped)

    ``datetime.isoformat()`` is intentionally avoided: it appends ``T00:00:00`` to
    date-only parses, so the same calendar date would produce a different UUID depending
    on whether a time component was present in the source string.
    """
    val = val.strip()
    for fmt, granularity in _TIMESTAMP_FORMATS:
        try:
            dt = datetime.strptime(val, fmt)
            if granularity == "day":
                return dt.strftime("%Y-%m-%d"), "day"
            # Always render with seconds; strips microseconds and timezone markers.
            return dt.strftime("%Y-%m-%dT%H:%M:%S"), granularity
        except ValueError:
            continue
    return val, "unknown"


def _make_timepoint_id(iso_datetime: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"timepoint::{iso_datetime}"))


def _make_timepoint_node(iso_datetime: str, granularity: str, source_field: str) -> GraphNode:
    node_id = _make_timepoint_id(iso_datetime)
    return GraphNode(
        label=TIMEPOINT_LABEL,
        node_id=node_id,
        properties={
            "id": node_id,
            "iso_datetime": iso_datetime,
            "granularity": granularity,
            "source_field": source_field,
        },
    )


# ── Base parser ───────────────────────────────────────────────────────────────

class BaseDatasetParser(ABC):
    """Dataset-agnostic base parser. Emits unified EVENT/ACTOR/TIMEPOINT/DETAIL graph."""

    def __init__(
            self,
            collection_name: str,
            groq_api_key: str | None,
            llm_model: str,
            event_splitting_model: str,
            llm_seed: int = 42,
            debug: bool = False,
    ) -> None:
        self.collection_name = collection_name
        self.groq_api_key = groq_api_key
        self.llm_model = llm_model
        self.event_splitting_model = event_splitting_model
        self.llm_seed = llm_seed
        self.debug = debug

    def parse_record(self, record: EvidenceRecord) -> tuple[list[GraphNode], list[GraphEdge]]:
        sub_records = split_evidence(
            record=record,
            groq_api_key=self.groq_api_key,
            llm_model=self.event_splitting_model,
            llm_seed=self.llm_seed,
            debug=self.debug,
        )

        all_nodes: list[GraphNode] = []
        all_edges: list[GraphEdge] = []
        event_nodes: list[GraphNode] = []

        for sub in sub_records:
            event_node = self._build_event_node(sub)
            event_nodes.append(event_node)

            actor_nodes, detail_nodes = self._extract_entities(sub)

            timepoint_nodes = self._extract_timepoint_nodes(sub)
            if self.debug:
                actor_texts = [str(node.properties.get("name", "")) for node in actor_nodes]
                detail_texts = [str(node.properties.get("value", "")) for node in detail_nodes]
                timepoint_texts = [str(node.properties.get("iso_datetime", "")) for node in timepoint_nodes]
                debug_write(
                    self.debug,
                    (
                        f"NODES: EVENT={str(event_node.properties.get('text', ''))}; "
                        f"ACTOR={actor_texts}; DETAIL={detail_texts}; TIMEPOINT={timepoint_texts}"
                    ),
                )

            relations = self._build_event_subgraph_relations(
                event_node=event_node,
                actor_nodes=actor_nodes,
                timepoint_nodes=timepoint_nodes,
                detail_nodes=detail_nodes,
            )
            all_nodes.extend([event_node, *actor_nodes, *timepoint_nodes, *detail_nodes])
            all_edges.extend(relations)

        if len(event_nodes) > 1:
            all_edges.extend(self._build_same_subject_edges(event_nodes))
        return all_nodes, all_edges

    def _build_event_node(self, record: EvidenceRecord) -> GraphNode:
        props: dict[str, object] = {
            "id": record.evidence_id,
            "evidence_id": record.evidence_id,
            "text": record.text,
            "collection": self.collection_name,
        }
        if record.original_evidence_id:
            props["source_evidence_id"] = record.original_evidence_id
        return GraphNode(label=EVENT_LABEL, node_id=record.evidence_id, properties=props)

    def _extract_entities(self, record: EvidenceRecord) -> tuple[list[GraphNode], list[GraphNode]]:
        """Return (actor_nodes, detail_nodes) via a single LLM call.

        Skips extraction and returns ([], []) when no groq_api_key is set.
        """
        if not self.groq_api_key:
            return [], []
        return extract_entities(
            text=record.text,
            groq_api_key=self.groq_api_key,
            llm_model=self.llm_model,
            llm_seed=self.llm_seed,
            evidence_id=record.evidence_id,
            debug=self.debug,
        )

    def _extract_timepoint_nodes(self, record: EvidenceRecord) -> list[GraphNode]:
        return []

    @staticmethod
    def _build_event_subgraph_relations(
            event_node: GraphNode,
            actor_nodes: list[GraphNode],
            timepoint_nodes: list[GraphNode],
            detail_nodes: list[GraphNode],
    ) -> list[GraphEdge]:
        edges: list[GraphEdge] = []

        for actor in actor_nodes:
            if actor.label != ACTOR_LABEL:
                continue
            edges += [
                GraphEdge(label="INVOLVES_ACTOR", from_node_id=event_node.node_id, to_node_id=actor.node_id,
                          properties={}),
                GraphEdge(label="IS_INVOLVED_IN", from_node_id=actor.node_id, to_node_id=event_node.node_id,
                          properties={}),
            ]

        for tp in timepoint_nodes:
            if tp.label != TIMEPOINT_LABEL:
                continue
            edges += [
                GraphEdge(label="OCCURRED_ON", from_node_id=event_node.node_id, to_node_id=tp.node_id, properties={}),
                GraphEdge(label="HAS_EVENT", from_node_id=tp.node_id, to_node_id=event_node.node_id, properties={}),
            ]

        for detail in detail_nodes:
            if detail.label != DETAIL_LABEL:
                continue
            edges += [
                GraphEdge(label="INVOLVES_DETAIL", from_node_id=event_node.node_id, to_node_id=detail.node_id,
                          properties={}),
                GraphEdge(label="IS_DETAIL_OF", from_node_id=detail.node_id, to_node_id=event_node.node_id,
                          properties={}),
            ]

        return edges

    @staticmethod
    def _build_same_subject_edges(event_nodes: list[GraphNode]) -> list[GraphEdge]:
        """Connect all split event nodes pairwise with bidirectional SAME_SUBJECT edges."""
        edges: list[GraphEdge] = []
        for i, node_a in enumerate(event_nodes):
            for node_b in event_nodes[i + 1:]:
                edges += [
                    GraphEdge(label=SAME_SUBJECT_LABEL, from_node_id=node_a.node_id, to_node_id=node_b.node_id,
                              properties={}),
                    GraphEdge(label=SAME_SUBJECT_LABEL, from_node_id=node_b.node_id, to_node_id=node_a.node_id,
                              properties={}),
                ]
        return edges


# ── Dataset-specific parsers ──────────────────────────────────────────────────

class HoHParser(BaseDatasetParser):
    """Parser for HoH-QAs (`russwest404/HoH-QAs`) collections.

    Metadata guaranteed fields: query, answer.
    Timestamp fields probed in order: last_modified_time, published_at, timestamp.
    """

    _TIMESTAMP_FIELDS = ("last_modified_time", "published_at", "timestamp")

    def _extract_timepoint_nodes(self, record: EvidenceRecord) -> list[GraphNode]:
        for row in record.metadata_rows:
            for field in self._TIMESTAMP_FIELDS:
                val = row.get(field)
                if val and isinstance(val, str):
                    iso_dt, granularity = _normalize_timestamp(val)
                    return [_make_timepoint_node(iso_dt, granularity, field)]
        return []


class MHQAParser(BaseDatasetParser):
    """Parser for MultiHopRAG (`yixuantt/MultiHopRAG`) collections.

    Metadata guaranteed fields: query, answer.
    Timestamp field: published_at (ISO 8601, optional).
    """

    def _extract_timepoint_nodes(self, record: EvidenceRecord) -> list[GraphNode]:
        for row in record.metadata_rows:
            val = row.get("published_at")
            if val and isinstance(val, str):
                iso_dt, granularity = _normalize_timestamp(val)
                return [_make_timepoint_node(iso_dt, granularity, "published_at")]
        return []


class ConMMParser(BaseDatasetParser):
    """Parser for Construction Meeting Minutes (ConMM) collections.

    ConMM v2 mirrors HoH: every metadata row is a QA row (`query` present) that
    carries the state date under `last_modified_time` (with `published_at` as a
    duplicate). Source-metadata rows were dropped, so the timepoint is read from
    the QA rows themselves, probing the same fields as HoH.
    """

    _TIMESTAMP_FIELDS = ("last_modified_time", "published_at", "timestamp")

    def _extract_timepoint_nodes(self, record: EvidenceRecord) -> list[GraphNode]:
        for row in record.metadata_rows:
            for field in self._TIMESTAMP_FIELDS:
                val = row.get(field)
                if val and isinstance(val, str):
                    iso_dt, granularity = _normalize_timestamp(val)
                    return [_make_timepoint_node(iso_dt, granularity, field)]
        return []
