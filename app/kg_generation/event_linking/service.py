from __future__ import annotations

from .core import AnchorDetector, EventGraphSnapshot
from .same_thread_linker import SameThreadLinker
from ..contracts import EventLinker, GraphWriter
from ..models import EventContext


class PostWriteEventLinker(EventLinker):
    """Links freshly-written EVENT nodes to prior EVENT nodes using pluggable anchor detection."""

    def __init__(
            self,
            writer: GraphWriter,
            anchor_detector: AnchorDetector,
            relationship_creator: SameThreadLinker,
            debug: bool = False,
    ) -> None:
        self.writer = writer
        self.anchor_detector = anchor_detector
        self.relationship_creator = relationship_creator
        self._context_by_id: dict[str, EventContext] = {}
        self._initialized = False
        self.debug = debug

    def link_new_events(self, event_ids: list[str]) -> int:
        if not event_ids:
            return 0

        self._ensure_cache_loaded(exclude_event_ids=set(event_ids))

        new_contexts = self.writer.fetch_event_contexts(event_ids=event_ids)
        if not new_contexts:
            return 0

        context_by_id = {**self._context_by_id, **{ctx.event_id: ctx for ctx in new_contexts}}
        candidate_pool = list(self._context_by_id.values())
        event_graph = EventGraphSnapshot(self.writer.fetch_event_link_edges())
        written = 0
        for new_event in new_contexts:
            anchors = self.anchor_detector.detect_anchors(new_event=new_event, candidate_events=candidate_pool)
            plan = self.relationship_creator.build_mutation_plan(
                new_event=new_event,
                anchors=anchors,
                context_by_id=context_by_id,
                event_graph=event_graph,
            )
            written += self.writer.apply_event_edge_mutations(
                add_edges=plan.add_edges,
                remove_edges=plan.remove_edges,
            )
            event_graph.apply_mutation_plan(plan)
            self._context_by_id[new_event.event_id] = new_event
            candidate_pool.append(new_event)
            self.anchor_detector.register_new(new_event)

        for ctx in new_contexts:
            self._context_by_id[ctx.event_id] = ctx
        return written

    def _ensure_cache_loaded(self, exclude_event_ids: set[str] | None = None) -> None:
        if self._initialized:
            return
        existing_contexts = self.writer.fetch_event_contexts(event_ids=None)
        if exclude_event_ids:
            existing_contexts = [ctx for ctx in existing_contexts if ctx.event_id not in exclude_event_ids]
        self._context_by_id = {ctx.event_id: ctx for ctx in existing_contexts}
        self.anchor_detector.register_existing(existing_contexts)
        self._initialized = True
