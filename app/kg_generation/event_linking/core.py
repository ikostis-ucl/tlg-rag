from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer

from app.faiss_compat import faiss, l2_normalize
from ..debug_utils import debug_write, format_event_context_debug
from ..models import (
    AMENDED_BY_LABEL,
    AnchorCandidate,
    EventContext,
    GraphEdge,
    STABLE_WITH_LABEL,
    SUPERSEDES_LABEL,
)
from ..prompts.event_linking import RELATION_JUDGE_SYSTEM_PROMPT, RELATION_JUDGE_USER_PROMPT_TEMPLATE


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


@dataclass(frozen=True)
class CandidateRelation:
    anchor: AnchorCandidate
    context: EventContext
    relation: str
    reason: str
    older_context: EventContext
    newer_context: EventContext
    temporal_side: str
    time_sort_key: tuple[int, str]


class EventGraphSnapshot:
    """In-memory canonical view of existing event-event relations."""

    def __init__(self, edges: Iterable[GraphEdge] = ()) -> None:
        self._supersedes: set[tuple[str, str]] = set()
        self._stable_pairs: set[frozenset[str]] = set()
        for edge in edges:
            self._apply_edge(edge, add=True)

    def direct_relation(self, event_a_id: str, event_b_id: str) -> str | None:
        if frozenset({event_a_id, event_b_id}) in self._stable_pairs:
            return STABLE_WITH_LABEL
        if (event_a_id, event_b_id) in self._supersedes or (event_b_id, event_a_id) in self._supersedes:
            return SUPERSEDES_LABEL
        return None

    def connected_components(self, event_ids: Iterable[str]) -> list[set[str]]:
        members = {event_id for event_id in event_ids if event_id}
        if not members:
            return []

        adjacency: dict[str, set[str]] = {event_id: set() for event_id in members}
        for newer_id, older_id in self._supersedes:
            if newer_id in members and older_id in members:
                adjacency[newer_id].add(older_id)
                adjacency[older_id].add(newer_id)
        for pair in self._stable_pairs:
            pair_members = [event_id for event_id in pair if event_id in members]
            if len(pair_members) != 2:
                continue
            left_id, right_id = pair_members
            adjacency[left_id].add(right_id)
            adjacency[right_id].add(left_id)

        components: list[set[str]] = []
        seen: set[str] = set()
        for event_id in members:
            if event_id in seen:
                continue
            stack = [event_id]
            component: set[str] = set()
            while stack:
                current = stack.pop()
                if current in seen:
                    continue
                seen.add(current)
                component.add(current)
                stack.extend(neighbor for neighbor in adjacency[current] if neighbor not in seen)
            components.append(component)
        return components

    def apply_mutation_plan(self, plan: EventEdgeMutationPlan) -> None:
        for edge in plan.remove_edges:
            self._apply_edge(edge, add=False)
        for edge in plan.add_edges:
            self._apply_edge(edge, add=True)

    def _apply_edge(self, edge: GraphEdge, add: bool) -> None:
        if edge.from_node_id == edge.to_node_id:
            return
        if edge.label == SUPERSEDES_LABEL:
            key = (edge.from_node_id, edge.to_node_id)
            if add:
                self._supersedes.add(key)
            else:
                self._supersedes.discard(key)
            return
        if edge.label == STABLE_WITH_LABEL:
            key = frozenset({edge.from_node_id, edge.to_node_id})
            if len(key) != 2:
                return
            if add:
                self._stable_pairs.add(key)
            else:
                self._stable_pairs.discard(key)


class RelationshipCreator:
    """Plan chain-aware EVENT mutations while preserving transitive reduction."""

    def __init__(
            self,
            embedding_model: str,
            model_cache_dir: str,
            max_predecessors: int,
            relation_judge_band_low: float,
            stable_restatement_similarity: float,
            groq_api_key: str | None,
            relation_llm_model: str,
            llm_seed: int = 42,
            embedding_backend: SentenceTransformer | None = None,
            debug: bool = False,
            abl_uniform_relations: bool = False,
            abl_no_relation_judge: bool = False,
    ) -> None:
        self.embedding_model = embedding_backend or SentenceTransformer(embedding_model, cache_folder=model_cache_dir)
        self.max_predecessors = max(1, max_predecessors)
        self.relation_judge_band_low = relation_judge_band_low
        self.stable_restatement_similarity = stable_restatement_similarity
        self.groq_api_key = groq_api_key
        self.relation_llm_model = relation_llm_model
        self.llm_seed = llm_seed
        self._groq_client = Groq(api_key=groq_api_key) if groq_api_key else None
        self.debug = debug
        # Ablation switches (already gated by ablation_mode upstream).
        self.abl_uniform_relations = abl_uniform_relations
        self.abl_no_relation_judge = abl_no_relation_judge

    def build_mutation_plan(
            self,
            new_event: EventContext,
            anchors: list[AnchorCandidate],
            context_by_id: dict[str, EventContext],
            event_graph: EventGraphSnapshot,
    ) -> EventEdgeMutationPlan:
        if not anchors:
            self._debug_no_attachment(new_event, "no_anchor_candidates")
            return EventEdgeMutationPlan()

        candidate_relations, no_link_reasons = self._resolve_candidate_relations(
            new_event=new_event,
            anchors=anchors,
            context_by_id=context_by_id,
        )
        if not candidate_relations:
            self._debug_no_attachment(new_event, no_link_reasons[0] if no_link_reasons else "relation_policy_rejected")
            return EventEdgeMutationPlan()

        if self._requires_single_boundary_resolution(candidate_relations, event_graph):
            primary = self._choose_primary_relation(candidate_relations)
            if primary is None:
                self._debug_no_attachment(new_event, "component_selection_rejected")
                return EventEdgeMutationPlan()
            plan = self._finalize_plan(
                add_edges=self._edges_for_relation(
                    older_context=primary.older_context,
                    newer_context=primary.newer_context,
                    relation=primary.relation,
                ),
            )
            self._debug_plan(new_event, plan)
            return plan

        component_plans = self._build_component_plans(
            new_event=new_event,
            candidate_relations=candidate_relations,
            event_graph=event_graph,
        )
        limited_plans = component_plans[: self.max_predecessors]
        merged = self._merge_component_plans(limited_plans)
        if not merged.add_edges:
            self._debug_no_attachment(new_event, "component_selection_rejected")
        else:
            self._debug_plan(new_event, merged)
        return merged

    def build_edges(
            self,
            new_event: EventContext,
            anchors: list[AnchorCandidate],
            context_by_id: dict[str, EventContext],
            event_graph: EventGraphSnapshot | None = None,
    ) -> list[GraphEdge]:
        plan = self.build_mutation_plan(
            new_event=new_event,
            anchors=anchors,
            context_by_id=context_by_id,
            event_graph=event_graph or EventGraphSnapshot(),
        )
        return list(plan.add_edges)

    def _build_component_plans(
            self,
            new_event: EventContext,
            candidate_relations: list[CandidateRelation],
            event_graph: EventGraphSnapshot,
    ) -> list[tuple[float, EventEdgeMutationPlan]]:
        relations_by_id = {item.context.event_id: item for item in candidate_relations}
        components = event_graph.connected_components(relations_by_id.keys())
        covered_ids = set().union(*components) if components else set()
        orphan_ids = set(relations_by_id.keys()) - covered_ids
        components.extend({event_id} for event_id in orphan_ids)

        component_plans: list[tuple[float, EventEdgeMutationPlan]] = []
        for component in components:
            relations = [relations_by_id[event_id] for event_id in component if event_id in relations_by_id]
            if not relations:
                continue
            score = max(item.anchor.score for item in relations)
            plan = self._plan_component_insertion(new_event=new_event, relations=relations, event_graph=event_graph)
            if plan.add_edges:
                component_plans.append((score, plan))
        component_plans.sort(key=lambda item: item[0], reverse=True)
        return component_plans

    def _plan_component_insertion(
            self,
            new_event: EventContext,
            relations: list[CandidateRelation],
            event_graph: EventGraphSnapshot,
    ) -> EventEdgeMutationPlan:
        older_candidates = self._sort_component_candidates(relations, side="older")
        newer_candidates = self._sort_component_candidates(relations, side="newer")
        ambiguous_candidates = sorted(relations, key=lambda item: (-item.anchor.score, item.context.event_id))

        older_neighbor = older_candidates[0] if older_candidates else None
        newer_neighbor = newer_candidates[0] if newer_candidates else None

        if older_neighbor and newer_neighbor and older_neighbor.context.event_id == newer_neighbor.context.event_id:
            newer_neighbor = None

        if older_neighbor and newer_neighbor:
            direct_relation = event_graph.direct_relation(
                older_neighbor.context.event_id,
                newer_neighbor.context.event_id,
            )
            if direct_relation and self._is_triplet_coherent(
                    older_context=older_neighbor.context,
                    middle_context=new_event,
                    newer_context=newer_neighbor.context,
                    direct_relation=direct_relation,
            ):
                remove_edges = self._edges_for_relation(
                    older_context=older_neighbor.context,
                    newer_context=newer_neighbor.context,
                    relation=direct_relation,
                )
                add_edges = self._edges_for_relation(
                    older_context=older_neighbor.older_context,
                    newer_context=older_neighbor.newer_context,
                    relation=older_neighbor.relation,
                ) + self._edges_for_relation(
                    older_context=newer_neighbor.older_context,
                    newer_context=newer_neighbor.newer_context,
                    relation=newer_neighbor.relation,
                )
                debug_write(
                    self.debug,
                    (
                        "PLAN: INTERJECT"
                        f" | -{direct_relation}("
                        f"{format_event_context_debug(older_neighbor.context.text, older_neighbor.context.timepoint_iso)}"
                        f" → {format_event_context_debug(newer_neighbor.context.text, newer_neighbor.context.timepoint_iso)})"
                        f" | +{older_neighbor.relation}("
                        f"{format_event_context_debug(older_neighbor.context.text, older_neighbor.context.timepoint_iso)}"
                        f" → {format_event_context_debug(new_event.text, new_event.timepoint_iso)})"
                        f" +{newer_neighbor.relation}("
                        f"{format_event_context_debug(new_event.text, new_event.timepoint_iso)}"
                        f" → {format_event_context_debug(newer_neighbor.context.text, newer_neighbor.context.timepoint_iso)})"
                    ),
                )
                return self._finalize_plan(add_edges=add_edges, remove_edges=remove_edges)

            primary = self._choose_primary_relation([older_neighbor, newer_neighbor])
            if primary is not None:
                return self._finalize_plan(
                    add_edges=self._edges_for_relation(
                        older_context=primary.older_context,
                        newer_context=primary.newer_context,
                        relation=primary.relation,
                    ),
                )

        boundary = older_neighbor or newer_neighbor or (ambiguous_candidates[0] if ambiguous_candidates else None)
        if boundary is None:
            return EventEdgeMutationPlan()
        return self._finalize_plan(
            add_edges=self._edges_for_relation(
                older_context=boundary.older_context,
                newer_context=boundary.newer_context,
                relation=boundary.relation,
            ),
        )

    def _resolve_candidate_relations(
            self,
            new_event: EventContext,
            anchors: list[AnchorCandidate],
            context_by_id: dict[str, EventContext],
    ) -> tuple[list[CandidateRelation], list[str]]:
        best_anchor_by_id: dict[str, AnchorCandidate] = {}
        for anchor in anchors:
            current = best_anchor_by_id.get(anchor.event_id)
            if current is None or anchor.score > current.score:
                best_anchor_by_id[anchor.event_id] = anchor

        candidate_relations: list[CandidateRelation] = []
        no_link_reasons: list[str] = []
        for anchor in sorted(best_anchor_by_id.values(), key=lambda item: item.score, reverse=True):
            candidate_context = context_by_id.get(anchor.event_id)
            if candidate_context is None:
                no_link_reasons.append("missing_anchor_context")
                continue

            oriented = self._orient_pair(candidate_context, new_event)
            if oriented is None:
                no_link_reasons.append("self_match")
                continue
            older_context, newer_context, temporal_side = oriented
            relation, reason = self._resolve_relation(older_context=older_context, newer_context=newer_context)
            if relation is None:
                no_link_reasons.append(reason)
                continue
            candidate_relations.append(
                CandidateRelation(
                    anchor=anchor,
                    context=candidate_context,
                    relation=relation,
                    reason=reason,
                    older_context=older_context,
                    newer_context=newer_context,
                    temporal_side=temporal_side,
                    time_sort_key=self._time_sort_key(candidate_context.timepoint_iso),
                )
            )
            debug_write(
                self.debug,
                (
                    f"EVAL: {relation} ({reason})"
                    f" | newer={format_event_context_debug(newer_context.text, newer_context.timepoint_iso)}"
                    f" | older={format_event_context_debug(older_context.text, older_context.timepoint_iso)}"
                ),
            )
        return candidate_relations, no_link_reasons

    def _sort_component_candidates(self, relations: list[CandidateRelation], side: str) -> list[CandidateRelation]:
        filtered = [item for item in relations if item.temporal_side == side]
        if side == "older":
            return sorted(filtered, key=lambda item: (item.time_sort_key[0], item.time_sort_key[1], item.anchor.score), reverse=True)
        if side == "newer":
            return sorted(filtered, key=lambda item: (item.time_sort_key[0], item.time_sort_key[1], -item.anchor.score))
        return filtered

    def _choose_primary_relation(self, relations: list[CandidateRelation]) -> CandidateRelation | None:
        if not relations:
            return None
        return sorted(
            relations,
            key=lambda item: (
                item.anchor.score,
                item.time_sort_key[0],
                item.time_sort_key[1],
                item.temporal_side == "older",
            ),
            reverse=True,
        )[0]

    def _requires_single_boundary_resolution(
            self,
            candidate_relations: list[CandidateRelation],
            event_graph: EventGraphSnapshot,
    ) -> bool:
        has_older = any(item.temporal_side == "older" for item in candidate_relations)
        has_newer = any(item.temporal_side == "newer" for item in candidate_relations)
        if not (has_older and has_newer):
            return False

        relations_by_id = {item.context.event_id: item for item in candidate_relations}
        for component in event_graph.connected_components(relations_by_id.keys()):
            sides = {relations_by_id[event_id].temporal_side for event_id in component if event_id in relations_by_id}
            if "older" in sides and "newer" in sides:
                return False
        return True

    def _is_triplet_coherent(
            self,
            older_context: EventContext,
            middle_context: EventContext,
            newer_context: EventContext,
            direct_relation: str,
    ) -> bool:
        if not self._pair_is_subject_coherent(older_context, middle_context):
            return False
        if not self._pair_is_subject_coherent(middle_context, newer_context):
            return False
        if direct_relation in {SUPERSEDES_LABEL, STABLE_WITH_LABEL}:
            return True
        return self._pair_is_subject_coherent(older_context, newer_context)

    def _pair_is_subject_coherent(self, left_context: EventContext, right_context: EventContext) -> bool:
        if left_context.event_id == right_context.event_id:
            return False
        if left_context.actor_ids.intersection(right_context.actor_ids):
            return True
        if left_context.detail_ids.intersection(right_context.detail_ids):
            return True
        return self._cosine_similarity(left_context.text, right_context.text) >= self.relation_judge_band_low

    def _merge_component_plans(self, component_plans: list[tuple[float, EventEdgeMutationPlan]]) -> EventEdgeMutationPlan:
        add_edges: list[GraphEdge] = []
        remove_edges: list[GraphEdge] = []
        for _, plan in component_plans:
            add_edges.extend(plan.add_edges)
            remove_edges.extend(plan.remove_edges)
        return self._finalize_plan(add_edges=add_edges, remove_edges=remove_edges)

    def _finalize_plan(
            self,
            add_edges: Iterable[GraphEdge],
            remove_edges: Iterable[GraphEdge] = (),
    ) -> EventEdgeMutationPlan:
        remove_by_key: dict[tuple[str, str, str], GraphEdge] = {}
        for edge in remove_edges:
            if edge.from_node_id == edge.to_node_id:
                continue
            remove_by_key[(edge.label, edge.from_node_id, edge.to_node_id)] = edge

        add_by_key: dict[tuple[str, str, str], GraphEdge] = {}
        for edge in add_edges:
            if edge.from_node_id == edge.to_node_id:
                continue
            add_by_key[(edge.label, edge.from_node_id, edge.to_node_id)] = edge

        for key in tuple(remove_by_key.keys()):
            if key in add_by_key:
                remove_by_key.pop(key, None)

        return EventEdgeMutationPlan(
            add_edges=tuple(add_by_key.values()),
            remove_edges=tuple(remove_by_key.values()),
        )

    @staticmethod
    def _time_sort_key(timepoint_iso: str | None) -> tuple[int, str]:
        if not timepoint_iso:
            return 0, ""
        return 1, timepoint_iso

    def _orient_pair(
            self,
            candidate_context: EventContext,
            new_event: EventContext,
    ) -> tuple[EventContext, EventContext, str] | None:
        if candidate_context.event_id == new_event.event_id:
            return None

        temporal_cmp = self._compare_temporal(candidate_context.timepoint_iso, new_event.timepoint_iso)
        if temporal_cmp is None:
            if candidate_context.event_id <= new_event.event_id:
                return candidate_context, new_event, "older"
            return new_event, candidate_context, "newer"
        if temporal_cmp <= 0:
            return candidate_context, new_event, "older"
        return new_event, candidate_context, "newer"

    @staticmethod
    def _compare_temporal(left_iso: str | None, right_iso: str | None) -> int | None:
        if left_iso is None or right_iso is None:
            return None
        try:
            left_dt = datetime.fromisoformat(left_iso)
            right_dt = datetime.fromisoformat(right_iso)
        except Exception:
            return None
        if left_dt < right_dt:
            return -1
        if left_dt > right_dt:
            return 1
        return 0

    @staticmethod
    def _edges_for_relation(
            older_context: EventContext,
            newer_context: EventContext,
            relation: str,
    ) -> list[GraphEdge]:
        if relation == SUPERSEDES_LABEL:
            return [
                GraphEdge(
                    label=SUPERSEDES_LABEL,
                    from_node_id=newer_context.event_id,
                    to_node_id=older_context.event_id,
                    properties={},
                ),
                GraphEdge(
                    label=AMENDED_BY_LABEL,
                    from_node_id=older_context.event_id,
                    to_node_id=newer_context.event_id,
                    properties={},
                ),
            ]
        if relation == STABLE_WITH_LABEL:
            return [
                GraphEdge(
                    label=STABLE_WITH_LABEL,
                    from_node_id=newer_context.event_id,
                    to_node_id=older_context.event_id,
                    properties={},
                ),
                GraphEdge(
                    label=STABLE_WITH_LABEL,
                    from_node_id=older_context.event_id,
                    to_node_id=newer_context.event_id,
                    properties={},
                ),
            ]
        return []

    def _debug_plan(self, new_event: EventContext, plan: EventEdgeMutationPlan) -> None:
        if plan.remove_edges:
            # INTERJECT already emitted a detailed log from _plan_component_insertion
            return
        if not plan.add_edges:
            return
        # Collect unique relation labels from add_edges (skip inverse AMENDED_BY labels)
        labels = dict.fromkeys(e.label for e in plan.add_edges if e.label != "AMENDED_BY")
        relation_str = "+".join(labels) if labels else "?"
        debug_write(
            self.debug,
            f"PLAN: ATTACH {relation_str}"
            f" | event={format_event_context_debug(new_event.text, new_event.timepoint_iso)}"
            f" | {len(plan.add_edges)} edge(s) written",
        )

    def _debug_no_attachment(self, new_event: EventContext, reason: str) -> None:
        debug_write(
            self.debug,
            (
                f"PLAN: NO_ATTACHMENT ({reason})"
                f" | event={format_event_context_debug(new_event.text, new_event.timepoint_iso)}"
            ),
        )

    def _resolve_relation(self, older_context: EventContext, newer_context: EventContext) -> tuple[str | None, str]:
        if older_context.event_id == newer_context.event_id:
            return None, "self_match"
        if not self._is_temporally_valid(older_context.timepoint_iso, newer_context.timepoint_iso):
            return None, "temporal_order"
        if self._is_exact_duplicate_event_pair(older_context, newer_context):
            return None, "exact_text_timepoint_duplicate"

        # Ablation: remove state-transition semantics by labeling every valid pair STABLE_WITH.
        if self.abl_uniform_relations:
            return STABLE_WITH_LABEL, "ablation_uniform_relations"

        # Relation type is decided by whether the FACTUAL CONTENT changed, not by surface
        # text similarity. For factual-update data a high embedding cosine signals "same
        # subject" (a thread-membership cue), not "unchanged": a one-token value edit keeps
        # cosine ~0.98 yet is a genuine supersession, while a pure rephrase scores lower.
        # Deciding by cosine therefore inverts the signal and over-produces STABLE_WITH.
        older_norm, older_numbers = self._content_signature(older_context.text)
        newer_norm, newer_numbers = self._content_signature(newer_context.text)

        # 1. Provably unchanged: identical normalized text (padded copies, verbatim
        #    reaffirmation with only a newer timestamp). This is the only sure STABLE case.
        if older_norm and older_norm == newer_norm:
            return STABLE_WITH_LABEL, "content_identical"

        # 2. A numeric/date value changed -> a definite update.
        if older_numbers != newer_numbers:
            return SUPERSEDES_LABEL, "numeric_delta"

        # 3. Text differs with no numeric/date delta: either a restatement of the same
        #    fact (reworded, e.g. another source) which is STABLE, or an entity/qualitative
        #    change (team, status) which SUPERSEDES. The facts are already checked, so the
        #    wording-only case is decided by meaning: very high cosine == the same fact
        #    restated, otherwise ask the judge, otherwise default to an update. This is
        #    safe because a value edit was caught in step 2 and can never reach here.
        similarity = self._cosine_similarity(older_context.text, newer_context.text)
        if similarity >= self.stable_restatement_similarity:
            return STABLE_WITH_LABEL, "restatement_high_similarity"
        if (
                similarity >= self.relation_judge_band_low
                and self.groq_api_key
                and not self.abl_no_relation_judge
        ):
            judged = self._judge_relation(older_context.text, newer_context.text)
            if judged == STABLE_WITH_LABEL:
                return STABLE_WITH_LABEL, "llm_judge_stable"
            if judged == SUPERSEDES_LABEL:
                return SUPERSEDES_LABEL, "llm_judge_supersedes"

        return SUPERSEDES_LABEL, "default_supersedes"

    _NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")

    @classmethod
    def _content_signature(cls, text: str) -> tuple[str, tuple[str, ...]]:
        """Return (normalized_text, numeric_tokens) for the factual-delta decision.

        normalized_text lower-cases, drops incidental punctuation and collapses
        whitespace, so a verbatim copy (e.g. a padded state) compares equal.
        numeric_tokens is the ordered list of numbers/dates in the text (commas
        stripped); any difference marks a value change, i.e. a supersession.
        """
        raw = text or ""
        norm = re.sub(r"[^\w\s]", "", raw.casefold())
        norm = re.sub(r"\s+", " ", norm).strip()
        numbers = tuple(match.replace(",", "") for match in cls._NUMBER_RE.findall(raw))
        return norm, numbers

    @staticmethod
    def _is_exact_duplicate_event_pair(older_context: EventContext, newer_context: EventContext) -> bool:
        older_timepoint = (older_context.timepoint_iso or "").strip()
        newer_timepoint = (newer_context.timepoint_iso or "").strip()
        if not older_timepoint or older_timepoint != newer_timepoint:
            return False

        older_text = older_context.text.strip()
        newer_text = newer_context.text.strip()
        return bool(older_text) and older_text == newer_text

    @staticmethod
    def _is_temporally_valid(older_iso: str | None, newer_iso: str | None) -> bool:
        if older_iso is None or newer_iso is None:
            return True

        try:
            older_dt = datetime.fromisoformat(older_iso)
            newer_dt = datetime.fromisoformat(newer_iso)
            return older_dt <= newer_dt
        except Exception:
            return True

    def _cosine_similarity(self, text_a: str, text_b: str) -> float:
        embeddings = self.embedding_model.encode([text_a, text_b], convert_to_numpy=True, show_progress_bar=False).astype(
            np.float32
        )
        embeddings = l2_normalize(embeddings)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings[0:1])
        scores, _ = index.search(embeddings[1:2], k=1)
        return float(scores[0][0])

    def _judge_relation(self, older_text: str, newer_text: str) -> str | None:
        if self._groq_client is None:
            return None
        try:
            response = self._groq_client.chat.completions.create(
                model=self.relation_llm_model,
                messages=[
                    {"role": "system", "content": RELATION_JUDGE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": RELATION_JUDGE_USER_PROMPT_TEMPLATE.format(
                            older_event=older_text,
                            newer_event=newer_text,
                        ),
                    },
                ],
                temperature=0.0,
                seed=self.llm_seed,
                max_tokens=8,
            )
            raw = (response.choices[0].message.content or "").strip().upper()
            if raw.startswith(SUPERSEDES_LABEL):
                return SUPERSEDES_LABEL
            if raw.startswith(STABLE_WITH_LABEL):
                return STABLE_WITH_LABEL
            return None
        except Exception:
            return None
