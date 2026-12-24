from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer

from app.faiss_compat import faiss, l2_normalize
from .concept_extractor import is_quantity_like
from .debug_utils import debug_write
from .models import ACTOR_LABEL, DETAIL_LABEL, GraphEdge, GraphNode
from .normalization import normalize_entity_key
from .prompts.entity_deduplication import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

ACTOR_OR_DETAIL = Literal["ACTOR", "DETAIL"]


@dataclass(frozen=True)
class EntityCandidate:
    node_id: str
    label: ACTOR_OR_DETAIL
    value: str
    entity_type: str
    context_text: str
    normalized_key: str
    is_existing: bool


class EntityDeduplicator:
    """Three-layer ACTOR/DETAIL deduplication.

    Layer 1: enhanced exact normalization
    Layer 2: FAISS cosine similarity > 0.95
    Layer 3: Groq LLM judge in similarity band [0.80, 0.95)
    """

    def __init__(
            self,
            embedding_model: str,
            model_cache_dir: str,
            groq_api_key: str | None,
            dedup_llm_model: str,
            llm_seed: int = 42,
            embedding_backend: SentenceTransformer | None = None,
            debug: bool = False,
            abl_no_dedup_judge: bool = False,
            sim_high: float = 0.95,
            sim_low: float = 0.80,
    ) -> None:
        self.embedding_model = embedding_backend or SentenceTransformer(embedding_model, cache_folder=model_cache_dir)
        self.groq_api_key = groq_api_key
        self.dedup_llm_model = dedup_llm_model
        self.llm_seed = llm_seed
        self._embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        self._groq_client = Groq(api_key=groq_api_key) if groq_api_key else None
        self.debug = debug
        # Ablation switch (already gated by ablation_mode upstream).
        self.abl_no_dedup_judge = abl_no_dedup_judge
        # Entity-matching thresholds (config-driven).
        self.sim_high = sim_high
        self.sim_low = sim_low

    def deduplicate_batch(
            self,
            nodes: list[GraphNode],
            edges: list[GraphEdge],
            existing_nodes_by_label: dict[ACTOR_OR_DETAIL, list[GraphNode]],
    ) -> tuple[list[GraphNode], list[GraphEdge]]:
        remap: dict[str, str] = {}

        for label in (ACTOR_LABEL, DETAIL_LABEL):
            remap.update(
                self._deduplicate_label(
                    label=label,
                    nodes=nodes,
                    existing_nodes=existing_nodes_by_label.get(label, []),
                )
            )

        resolved_remap = {source: self._resolve_target(target, remap) for source, target in remap.items()}
        return self._apply_remap(nodes, edges, resolved_remap)

    def _deduplicate_label(
            self,
            label: ACTOR_OR_DETAIL,
            nodes: list[GraphNode],
            existing_nodes: list[GraphNode],
    ) -> dict[str, str]:
        current_candidates = [self._to_candidate(node, is_existing=False) for node in nodes if node.label == label]
        existing_candidates = [self._to_candidate(node, is_existing=True) for node in existing_nodes if
                               node.label == label]
        if not current_candidates:
            return {}

        remap: dict[str, str] = {}

        # Layer 1: exact enhanced normalization against existing graph first, then within current batch.
        existing_by_key = {candidate.normalized_key: candidate.node_id for candidate in existing_candidates}
        current_by_key: dict[str, str] = {}
        canonical_current: list[EntityCandidate] = []

        for candidate in current_candidates:
            if candidate.normalized_key in existing_by_key:
                remap[candidate.node_id] = existing_by_key[candidate.normalized_key]
                debug_write(
                    self.debug,
                    (
                        f"MERGE: exact(existing) '{candidate.value}' -> existing normalized match "
                        f"(normalized_key={candidate.normalized_key})"
                    ),
                )
                continue

            if candidate.normalized_key in current_by_key:
                remap[candidate.node_id] = current_by_key[candidate.normalized_key]
                debug_write(
                    self.debug,
                    (
                        f"MERGE: exact(batch) '{candidate.value}' -> prior batch normalized match "
                        f"(normalized_key={candidate.normalized_key})"
                    ),
                )
                continue

            current_by_key[candidate.normalized_key] = candidate.node_id
            canonical_current.append(candidate)

        if not canonical_current:
            return remap

        reference_candidates = list(existing_candidates)
        reference_embeddings = self._encode_candidates(reference_candidates)
        accepted_current: list[EntityCandidate] = []
        accepted_embeddings = np.empty((0, self._embedding_dim), dtype=np.float32)

        for candidate in canonical_current:
            if candidate.node_id in remap:
                continue

            combined_refs = [*reference_candidates, *accepted_current]
            combined_embs = self._stack_embeddings(reference_embeddings, accepted_embeddings)

            if not combined_refs or combined_embs.size == 0:
                accepted_current.append(candidate)
                accepted_embeddings = self._append_embedding(accepted_embeddings, self._encode_text(candidate.value))
                continue

            similarity, best_ref = self._best_match(candidate.value, combined_refs, combined_embs)
            if best_ref is None:
                accepted_current.append(candidate)
                accepted_embeddings = self._append_embedding(accepted_embeddings, self._encode_text(candidate.value))
                continue

            if label == ACTOR_LABEL and self._should_block_actor_merge(candidate, best_ref):
                debug_write(
                    self.debug,
                    f"BLOCKED: actor merge '{candidate.value}' vs '{best_ref.value}' "
                    f"(distinct actor identities)",
                )
                accepted_current.append(candidate)
                accepted_embeddings = self._append_embedding(accepted_embeddings, self._encode_text(candidate.value))
                continue

            # Safety net blocker: skip merge if both are quantity-like with different numeric values
            if self._should_block_quantity_merge(candidate, best_ref):
                debug_write(
                    self.debug,
                    f"BLOCKED: quantity-like merge '{candidate.value}' vs '{best_ref.value}' "
                    f"(both contain different numeric values)",
                )
                accepted_current.append(candidate)
                accepted_embeddings = self._append_embedding(accepted_embeddings, self._encode_text(candidate.value))
                continue

            # Layer 2: high similarity threshold (skip Layer 2 for DETAIL to be conservative)
            if label == DETAIL_LABEL:
                # For DETAIL, only allow Layer 2 merge if similarity is extremely high (near-identical)
                if similarity > 0.98:
                    remap[candidate.node_id] = best_ref.node_id
                    debug_write(
                        self.debug,
                        (
                            f"MERGE: high-sim(detail) '{candidate.value}' -> '{best_ref.value}' "
                            f"(score={similarity:.4f})"
                        ),
                    )
                    continue
            else:  # ACTOR
                if similarity > self.sim_high:
                    remap[candidate.node_id] = best_ref.node_id
                    debug_write(
                        self.debug,
                        (
                            f"MERGE: high-sim(actor) '{candidate.value}' -> '{best_ref.value}' "
                            f"(score={similarity:.4f})"
                        ),
                    )
                    continue

            # Layer 3: LLM judge (only for ACTOR, stricter for DETAIL)
            if (
                    self.sim_low <= similarity <= self.sim_high
                    and self.groq_api_key
                    and not self.abl_no_dedup_judge
            ):
                verdict = self._judge_candidate_pair(candidate, best_ref, label=label)
                debug_write(
                    self.debug,
                    (
                        f"JUDGE({label.lower()}): '{candidate.value}' ctx='{candidate.context_text}' vs "
                        f"'{best_ref.value}' ctx='{best_ref.context_text}' sim={similarity:.4f} verdict={verdict}"
                    ),
                )
                if verdict == "YES":
                    remap[candidate.node_id] = best_ref.node_id
                    continue

            accepted_current.append(candidate)
            accepted_embeddings = self._append_embedding(accepted_embeddings, self._encode_text(candidate.value))

        return remap

    def _to_candidate(self, node: GraphNode, is_existing: bool) -> EntityCandidate:
        if node.label == ACTOR_LABEL:
            value = str(node.properties.get("name", "")).strip()
            entity_type = str(node.properties.get("type", "other")).strip()
        else:
            value = str(node.properties.get("value", "")).strip()
            entity_type = str(node.properties.get("category", "other")).strip()

        normalized_key = normalize_entity_key(value, entity_type)
        context_text = str(node.properties.get("context_text", "")).strip()

        return EntityCandidate(
            node_id=node.node_id,
            label=node.label,
            value=value,
            entity_type=entity_type,
            context_text=context_text,
            normalized_key=normalized_key,
            is_existing=is_existing,
        )

    def _encode_candidates(self, candidates: list[EntityCandidate]) -> np.ndarray:
        if not candidates:
            return np.empty((0, self._embedding_dim), dtype=np.float32)
        texts = [candidate.value for candidate in candidates]
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return l2_normalize(embeddings.astype(np.float32))

    def _encode_text(self, text: str) -> np.ndarray:
        embedding = self.embedding_model.encode([text], convert_to_numpy=True, show_progress_bar=False).astype(
            np.float32)
        return l2_normalize(embedding)

    @staticmethod
    def _stack_embeddings(existing: np.ndarray, current: np.ndarray) -> np.ndarray:
        if existing.size == 0:
            return current
        if current.size == 0:
            return existing
        return np.vstack([existing, current]).astype(np.float32)

    @staticmethod
    def _append_embedding(existing: np.ndarray, new_embedding: np.ndarray) -> np.ndarray:
        if existing.size == 0:
            return new_embedding.astype(np.float32)
        return np.vstack([existing, new_embedding]).astype(np.float32)

    def _best_match(
            self,
            value: str,
            references: list[EntityCandidate],
            reference_embeddings: np.ndarray,
    ) -> tuple[float, EntityCandidate | None]:
        if not references or reference_embeddings.size == 0:
            return 0.0, None

        query = self._encode_text(value)
        index = self._build_index(reference_embeddings)

        distances, indices = index.search(query, k=1)
        best_index = int(indices[0][0])
        if best_index < 0:
            return 0.0, None
        return float(distances[0][0]), references[best_index]

    @staticmethod
    def _build_index(embeddings: np.ndarray):
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index

    def _judge_candidate_pair(self, candidate: EntityCandidate, reference: EntityCandidate, label: str = "ACTOR") -> Literal[
        "YES", "NO", "UNCERTAIN"]:
        if self._groq_client is None:
            return "UNCERTAIN"
        try:
            response = self._groq_client.chat.completions.create(
                model=self.dedup_llm_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": USER_PROMPT_TEMPLATE.format(
                            entity_a=candidate.value,
                            type_a=candidate.entity_type,
                            context_a=candidate.context_text or "(no context)",
                            entity_b=reference.value,
                            type_b=reference.entity_type,
                            context_b=reference.context_text or "(no context)",
                        ),
                    },
                ],
                temperature=0.0,
                seed=self.llm_seed,
                max_tokens=8,
            )
            raw = (response.choices[0].message.content or "").strip().upper()
            if raw.startswith("YES"):
                return "YES"
            if raw.startswith("NO"):
                return "NO"
            return "UNCERTAIN"
        except Exception:
            return "UNCERTAIN"

    @staticmethod
    def _should_block_quantity_merge(candidate: EntityCandidate, reference: EntityCandidate) -> bool:
        """Block merges between quantity-like strings with different numeric values (safety net)."""
        cand_qty = is_quantity_like(candidate.value)
        ref_qty = is_quantity_like(reference.value)

        if not (cand_qty and ref_qty):
            return False

        cand_nums = re.findall(r'[\d,\.]+', candidate.value)
        ref_nums = re.findall(r'[\d,\.]+', reference.value)

        if not cand_nums or not ref_nums:
            return False

        if cand_nums != ref_nums:
            return True

        return False

    @staticmethod
    def _should_block_actor_merge(candidate: EntityCandidate, reference: EntityCandidate) -> bool:
        """Block unsafe ACTOR merges unless the pair looks like a real alias/variant."""
        cand = candidate.value.strip()
        ref = reference.value.strip()
        if not cand or not ref:
            return False

        cand_key = candidate.normalized_key
        ref_key = reference.normalized_key
        if cand_key == ref_key:
            return False

        # Containment is usually a safe variant signal (e.g., "Apple" vs "Apple Inc").
        if cand_key in ref_key or ref_key in cand_key:
            return False

        # Acronym compatibility (e.g., "EU" vs "European Union").
        if EntityDeduplicator._is_acronym_pair(cand, ref):
            return False

        return True

    @staticmethod
    def _is_acronym_pair(a: str, b: str) -> bool:
        def _tokens(s: str) -> list[str]:
            return [tok for tok in re.findall(r"[A-Za-z]+", s) if tok]

        def _acronym(tokens: list[str]) -> str:
            return "".join(tok[0] for tok in tokens).upper()

        a_tokens = _tokens(a)
        b_tokens = _tokens(b)
        if not a_tokens or not b_tokens:
            return False

        a_join = "".join(a_tokens).upper()
        b_join = "".join(b_tokens).upper()

        a_acr = _acronym(a_tokens)
        b_acr = _acronym(b_tokens)
        return a_join == b_acr or b_join == a_acr

    @staticmethod
    def _resolve_target(target: str, remap: dict[str, str]) -> str:
        visited: set[str] = set()
        current = target
        while current in remap and current not in visited:
            visited.add(current)
            current = remap[current]
        return current

    def _apply_remap(
            self,
            nodes: list[GraphNode],
            edges: list[GraphEdge],
            remap: dict[str, str],
    ) -> tuple[list[GraphNode], list[GraphEdge]]:
        if not remap:
            return nodes, edges

        kept_nodes = [node for node in nodes if node.node_id not in remap]

        rewritten_edges = [
            GraphEdge(
                label=edge.label,
                from_node_id=remap.get(edge.from_node_id, edge.from_node_id),
                to_node_id=remap.get(edge.to_node_id, edge.to_node_id),
                properties=edge.properties,
            )
            for edge in edges
        ]

        unique_edges: dict[tuple[str, str, str], GraphEdge] = {}
        for edge in rewritten_edges:
            unique_edges[(edge.label, edge.from_node_id, edge.to_node_id)] = edge

        return kept_nodes, list(unique_edges.values())
