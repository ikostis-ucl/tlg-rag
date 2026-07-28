from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator

from .models import EvidenceRecord, EventContext, GraphEdge, GraphNode, NodeEmbeddingRecord


class EvidenceExtractor(ABC):
    @abstractmethod
    def iter_evidence(
            self,
            batch_size: int,
            limit: int | None = None,
            skip_ids: frozenset[str] = frozenset(),
    ) -> Iterator[list[EvidenceRecord]]:
        raise NotImplementedError

    def count_evidence(
            self,
            limit: int | None = None,
            skip_ids: frozenset[str] = frozenset(),
    ) -> int | None:
        return None


class GraphMapper(ABC):
    @abstractmethod
    def map_evidence(self, evidence: list[EvidenceRecord]) -> tuple[list[GraphNode], list[GraphEdge]]:
        raise NotImplementedError


class GraphWriter(ABC):
    @abstractmethod
    def graph_exists(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def drop_graph(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def setup(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def fetch_nodes_by_label(self, label: str) -> list[GraphNode]:
        raise NotImplementedError

    @abstractmethod
    def write(self, nodes: Iterable[GraphNode], edges: Iterable[GraphEdge]) -> tuple[int, int]:
        raise NotImplementedError

    @abstractmethod
    def upsert_node_embeddings(self, records: Iterable[NodeEmbeddingRecord]) -> int:
        raise NotImplementedError

    @abstractmethod
    def fetch_event_contexts(self, event_ids: list[str] | None = None) -> list[EventContext]:
        raise NotImplementedError

    @abstractmethod
    def upsert_event_edges(self, edges: Iterable[GraphEdge]) -> int:
        raise NotImplementedError

    @abstractmethod
    def fetch_event_link_edges(self, event_ids: list[str] | None = None) -> list[GraphEdge]:
        raise NotImplementedError

    @abstractmethod
    def apply_event_edge_mutations(self, add_edges: Iterable[GraphEdge], remove_edges: Iterable[GraphEdge]) -> int:
        raise NotImplementedError

    @abstractmethod
    def fetch_processed_evidence_ids(self) -> frozenset[str]:
        """Return the set of original evidence IDs that have already been written as EVENT nodes."""
        raise NotImplementedError


class EventLinker(ABC):
    @abstractmethod
    def link_new_events(self, event_ids: list[str]) -> int:
        raise NotImplementedError
