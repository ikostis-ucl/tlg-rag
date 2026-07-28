from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

EVENT_LABEL = "EVENT"
ACTOR_LABEL = "ACTOR"
TIMEPOINT_LABEL = "TIMEPOINT"
DETAIL_LABEL = "DETAIL"
SAME_SUBJECT_LABEL = "SAME_SUBJECT"
SAME_THREAD_LABEL = "SAME_THREAD"
SUPERSEDES_LABEL = "SUPERSEDES"
AMENDED_BY_LABEL = "AMENDED_BY"
STABLE_WITH_LABEL = "STABLE_WITH"


@dataclass(frozen=True)
class EvidenceRecord:
    """Canonical evidence row plus linked metadata rows from PostgreSQL."""

    evidence_id: str
    text: str
    metadata_rows: list[dict[str, object]]
    # Set when this record is a sub-event split from a larger chunk.
    original_evidence_id: str | None = None

    @property
    def is_split(self) -> bool:
        return self.original_evidence_id is not None


@dataclass(frozen=True)
class GraphNode:
    """Graph node payload to be persisted to Apache AGE."""

    label: str
    node_id: str
    properties: dict[str, object]


@dataclass(frozen=True)
class NodeEmbeddingRecord:
    """Persisted embedding payload for a graph node."""

    node_id: str
    node_label: str
    text: str
    embedding: list[float]
    embedding_model: str


@dataclass(frozen=True)
class GraphEdge:
    """Graph edge payload. Placeholder for future metadata relationships."""

    label: str
    from_node_id: str
    to_node_id: str
    properties: dict[str, object]


@dataclass(frozen=True)
class EventContext:
    """Projected EVENT neighborhood used for anchor detection and temporal linking."""

    event_id: str
    text: str
    timepoint_iso: str | None
    actor_ids: frozenset[str]
    detail_ids: frozenset[str]


@dataclass(frozen=True)
class AnchorCandidate:
    """Candidate older/same-time event selected by an anchor-detection strategy."""

    event_id: str
    score: float


@dataclass(frozen=True)
class KGRunStats:
    """Simple pipeline stats for logging and observability."""

    processed_evidence: int
    created_nodes: int
    created_edges: int
    finished_at_utc: str

    @staticmethod
    def from_counts(processed_evidence: int, created_nodes: int, created_edges: int) -> "KGRunStats":
        return KGRunStats(
            processed_evidence=processed_evidence,
            created_nodes=created_nodes,
            created_edges=created_edges,
            finished_at_utc=datetime.now(timezone.utc).isoformat(),
        )
