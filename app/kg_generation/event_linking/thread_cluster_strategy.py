from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from app.faiss_compat import l2_normalize
from .core import AnchorDetector
from ..models import AnchorCandidate, EventContext


class ThreadClusterAnchorDetector(AnchorDetector):
    """Attach events to subject threads by embedding similarity of the event text.

    An update to a fact keeps the surrounding text nearly identical (a value or a
    few words change), so consecutive states of one subject sit at very high cosine
    similarity while unrelated subjects sit far below. Grouping on that similarity
    survives detail changes (which broke the old entity-set overlap) and paraphrases
    (which break lexical diffing), and needs no reliable subject entity -- HoH
    evidence often only says "he". Threads are keyed by their seed event id.
    """

    def __init__(
            self,
            max_predecessors: int,
            thread_attach_threshold: float,
            embedding_model: str,
            model_cache_dir: str,
            embedding_backend: SentenceTransformer | None = None,
            debug: bool = False,
            abl_no_thread_isolation: bool = False,
    ) -> None:
        self.max_predecessors = max(1, max_predecessors)
        self.thread_attach_threshold = thread_attach_threshold
        self._embedding = embedding_backend or SentenceTransformer(embedding_model, cache_folder=model_cache_dir)
        self._threads: dict[str, list[EventContext]] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self.debug = debug
        # Ablation switch (already gated by ablation_mode upstream).
        self.abl_no_thread_isolation = abl_no_thread_isolation

    def register_existing(self, events: list[EventContext]) -> None:
        self._threads.clear()
        self._vectors.clear()
        for event in events:
            self._attach(event)

    def register_new(self, event: EventContext) -> None:
        self._attach(event)

    def _attach(self, event: EventContext) -> None:
        self._threads.setdefault(self._resolve_thread_id(event), []).append(event)

    def detect_anchors(self, new_event: EventContext, candidate_events: list[EventContext]) -> list[AnchorCandidate]:
        if self.abl_no_thread_isolation:
            # Ablation: ignore subject-thread partitioning; rank over all candidates.
            pool = [event for event in candidate_events if event.event_id != new_event.event_id]
        else:
            if not self._threads:
                return []
            thread_id = self._resolve_thread_id(new_event)
            pool = [event for event in self._threads.get(thread_id, []) if event.event_id != new_event.event_id]

        if not pool:
            return []

        ranked = sorted(
            (
                AnchorCandidate(event_id=event.event_id, score=self._similarity(new_event, event))
                for event in pool
            ),
            key=lambda item: item.score,
            reverse=True,
        )
        return ranked

    def _resolve_thread_id(self, event: EventContext) -> str:
        """Best-matching existing thread id, or this event's id if it starts a new thread.

        A thread is matched on the maximum cosine similarity between the event and any
        of the thread's members (not just the most recent one), so a thread that drifts
        across several states does not shed new members. Below the attach threshold the
        event seeds a new thread keyed by its own event id.
        """
        best_thread: str | None = None
        best_score = self.thread_attach_threshold
        for thread_id, thread_events in self._threads.items():
            if not thread_events:
                continue
            score = max(self._similarity(event, member) for member in thread_events)
            if score >= best_score:
                best_score = score
                best_thread = thread_id
        return best_thread if best_thread is not None else event.event_id

    def _vector(self, event: EventContext) -> np.ndarray:
        vec = self._vectors.get(event.event_id)
        if vec is None:
            encoded = self._embedding.encode(
                [event.text or ""], convert_to_numpy=True, show_progress_bar=False
            ).astype(np.float32)
            vec = l2_normalize(encoded)[0]
            self._vectors[event.event_id] = vec
        return vec

    def _similarity(self, event_a: EventContext, event_b: EventContext) -> float:
        return float(self._vector(event_a) @ self._vector(event_b))
