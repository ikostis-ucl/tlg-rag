from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

from ..models import AnchorCandidate, EventContext, GraphEdge


class AnchorDetector(ABC):
    """Select candidate subject events for a new EVENT node."""

    @abstractmethod
    def detect_anchors(self, new_event: EventContext, candidate_events: list[EventContext]) -> list[AnchorCandidate]:
        raise NotImplementedError

    def register_existing(self, events: Iterable[EventContext]) -> None:
        pass

    def register_new(self, event: EventContext) -> None:
        pass


@dataclass(frozen=True)
class EventEdgeMutationPlan:
    add_edges: tuple[GraphEdge, ...] = ()
    remove_edges: tuple[GraphEdge, ...] = ()
