from __future__ import annotations

from datetime import datetime

from dateutil import parser as dateutil_parser

from .core import EventEdgeMutationPlan
from ..models import AnchorCandidate, EventContext, GraphEdge, SAME_THREAD_LABEL


def _to_dt(iso: str | None) -> datetime | None:
    if not iso:
        return None
    try:
        return dateutil_parser.parse(iso).replace(tzinfo=None)
    except Exception:
        return None


class SameThreadLinker:
    """Insert each new EVENT into its timeline thread at its temporal position.

    Which thread an event belongs to is decided upstream by
    ``ThreadClusterAnchorDetector`` (embedding-similarity clustering, unchanged),
    which returns that thread's members. This linker then places the new event on
    the thread's time-ordered chain rather than appending it to the most similar
    member: it finds the temporally closest older and newer members and links the
    new event to them with a single untyped, bidirectional SAME_THREAD edge each.
    When the event lands between two currently consecutive states, it is
    *interjected* -- the now-bypassed direct edge between those two neighbors is
    removed and the new event is spliced in -- so a thread is always a single
    time-ordered SAME_THREAD path (one connected component). Edges carry no type;
    the as-of-query state is chosen by TIMEPOINT at retrieval time.
    """

    def __init__(self, debug: bool = False) -> None:
        self.debug = debug

    @staticmethod
    def _pair(a_id: str, b_id: str) -> tuple[GraphEdge, GraphEdge]:
        return (
            GraphEdge(label=SAME_THREAD_LABEL, from_node_id=a_id, to_node_id=b_id, properties={}),
            GraphEdge(label=SAME_THREAD_LABEL, from_node_id=b_id, to_node_id=a_id, properties={}),
        )

    def build_mutation_plan(
            self,
            new_event: EventContext,
            anchors: list[AnchorCandidate],
            context_by_id: dict[str, EventContext],
            event_graph: object | None = None,
    ) -> EventEdgeMutationPlan:
        if not anchors:
            return EventEdgeMutationPlan()

        # Thread members already seen (detector restricts anchors to the resolved thread).
        members: list[tuple[EventContext, float]] = []
        for anchor in anchors:
            if anchor.event_id == new_event.event_id:
                continue
            ctx = context_by_id.get(anchor.event_id)
            if ctx is not None:
                members.append((ctx, anchor.score))
        if not members:
            return EventEdgeMutationPlan()

        new_dt = _to_dt(new_event.timepoint_iso)
        older: list[tuple[EventContext, datetime]] = []   # members at-or-before the new event
        newer: list[tuple[EventContext, datetime]] = []   # members strictly after the new event
        if new_dt is not None:
            for ctx, _score in members:
                member_dt = _to_dt(ctx.timepoint_iso)
                if member_dt is None:
                    continue
                (older if member_dt <= new_dt else newer).append((ctx, member_dt))

        closest_older = max(older, key=lambda item: (item[1], item[0].event_id))[0] if older else None
        closest_newer = min(newer, key=lambda item: (item[1], item[0].event_id))[0] if newer else None

        add_edges: list[GraphEdge] = []
        remove_edges: list[GraphEdge] = []

        if closest_older is not None and closest_newer is not None:
            # Interject between the two consecutive neighbors: drop their direct link
            # (a no-op if they were not directly connected) and splice the new event in.
            remove_edges.extend(self._pair(closest_older.event_id, closest_newer.event_id))
            add_edges.extend(self._pair(new_event.event_id, closest_older.event_id))
            add_edges.extend(self._pair(new_event.event_id, closest_newer.event_id))
        elif closest_older is not None:
            add_edges.extend(self._pair(new_event.event_id, closest_older.event_id))
        elif closest_newer is not None:
            add_edges.extend(self._pair(new_event.event_id, closest_newer.event_id))
        else:
            # No usable timepoints: attach to the most similar member so the thread
            # still forms one connected component.
            nearest = max(members, key=lambda item: item[1])[0]
            add_edges.extend(self._pair(new_event.event_id, nearest.event_id))

        return EventEdgeMutationPlan(add_edges=tuple(add_edges), remove_edges=tuple(remove_edges))

    def build_edges(
            self,
            new_event: EventContext,
            anchors: list[AnchorCandidate],
            context_by_id: dict[str, EventContext],
            event_graph: object | None = None,
    ) -> list[GraphEdge]:
        return list(
            self.build_mutation_plan(
                new_event=new_event,
                anchors=anchors,
                context_by_id=context_by_id,
                event_graph=event_graph,
            ).add_edges
        )
