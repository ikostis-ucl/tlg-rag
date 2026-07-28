"""Shared utilities for anchor matching in inference retrievers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, TypeVar

import numpy as np

from app.faiss_compat import faiss
from app.kg_generation.concept_extractor import extract_concept
from app.kg_generation.normalization import normalize_entity_key
from app.kg_generation.utils import quote_cypher_string

_HIGH_SIMILARITY = 0.95
_LOW_SIMILARITY = 0.80


@dataclass(frozen=True)
class AnchorNode:
    """Canonical graph anchor node for entity-to-graph matching."""

    node_id: str
    value: str
    normalized_key: str
    context_text: str


def format_id_array(ids: list[str]) -> str:
    """Format a list of IDs as a Cypher array literal."""
    items = ", ".join(quote_cypher_string(i) for i in ids)
    return f"[{items}]"


def validate_faiss_backend() -> None:
    """Smoke-test that the FAISS backend supports IndexFlatIP; raises RuntimeError on failure."""
    if not hasattr(faiss, "IndexFlatIP"):
        raise RuntimeError("FAISS backend missing IndexFlatIP; cannot run retriever.")
    probe = faiss.IndexFlatIP(2)
    sample = np.array([[1.0, 0.0]], dtype=np.float32)
    probe.add(sample)
    probe.search(sample, 1)


class AnchorNodeLike(Protocol):
    node_id: str
    value: str
    normalized_key: str
    context_text: str


AnchorNodeT = TypeVar("AnchorNodeT", bound=AnchorNodeLike)


class RankAnchorCandidatesFn(Protocol):
    def __call__(
            self,
            query_entity: str,
            nodes: list[AnchorNodeLike],
            *,
            label: str,
    ) -> list[tuple[str, float]]:
        ...


class GetOrBuildCacheFn(Protocol):
    def __call__(
            self,
            *,
            label: str,
            nodes: list[AnchorNodeLike],
    ) -> tuple[list[str], np.ndarray, Any | None]:
        ...


class FetchNodeEmbeddingsFn(Protocol):
    def __call__(
            self,
            *,
            node_ids: list[str],
            label: str,
    ) -> dict[str, np.ndarray]:
        ...


class ExecuteCypherFn(Protocol):
    def __call__(self, cypher: str, projection: str) -> list[tuple[Any, ...]]:
        ...


def find_anchor_ids(
        *,
        label: str,
        entity_strings: list[str],
        fetch_anchor_nodes: Callable[[str], list[AnchorNodeLike]],
        rank_anchor_candidates: RankAnchorCandidatesFn,
        llm_judges_same_entity: Callable[[str, str, str, str], bool],
) -> list[str]:
    if not entity_strings:
        return []

    graph_nodes = fetch_anchor_nodes(label)
    if not graph_nodes:
        return []

    normalized_to_ids: dict[str, list[str]] = {}
    node_lookup: dict[str, AnchorNodeLike] = {}
    for node in graph_nodes:
        node_lookup[node.node_id] = node
        normalized_to_ids.setdefault(node.normalized_key, []).append(node.node_id)

    selected_ids: set[str] = set()
    for raw_entity in entity_strings:
        if not raw_entity.strip():
            continue

        # Extract concept first (strip numeric values for DETAIL entities)
        concept_entity = extract_concept(raw_entity)
        normalized_entity = normalize_entity_key(concept_entity, "")

        # Layer 1: exact normalized-key match.
        exact = normalized_to_ids.get(normalized_entity, [])
        if exact:
            selected_ids.update(exact)
            continue

        # Layer 2: embedding similarity threshold.
        best_scores = rank_anchor_candidates(concept_entity, graph_nodes, label=label)
        high = [node_id for node_id, score in best_scores if score > _HIGH_SIMILARITY]
        if high:
            selected_ids.update(high)
            continue

        # Layer 3: LLM judge for borderline candidates.
        borderline = [
            (node_id, score)
            for node_id, score in best_scores
            if _LOW_SIMILARITY <= score <= _HIGH_SIMILARITY
        ]
        if not borderline:
            continue

        for node_id, _ in borderline[:3]:  # cap judge calls
            candidate = node_lookup.get(node_id)
            if not candidate:
                continue
            if llm_judges_same_entity(concept_entity, candidate.value, candidate.context_text, label):
                selected_ids.add(node_id)

    return list(selected_ids)


def rank_anchor_candidates(
        *,
        query_entity: str,
        nodes: list[AnchorNodeLike],
        label: str,
        encode_texts: Callable[[list[str]], np.ndarray],
        l2_normalize: Callable[[np.ndarray], np.ndarray],
        get_or_build_anchor_embedding_cache: GetOrBuildCacheFn,
        faiss_backend: Any | None,
) -> list[tuple[str, float]]:
    if not nodes:
        return []

    query_vec = encode_texts([query_entity])
    query_vec = l2_normalize(query_vec)

    node_ids, node_vecs, ann_index = get_or_build_anchor_embedding_cache(label=label, nodes=nodes)
    top_k = min(10, len(node_ids))
    if top_k <= 0:
        return []

    if ann_index is None or faiss_backend is None:
        raise RuntimeError("FAISS backend is required for anchor similarity search.")

    scores, indices = ann_index.search(query_vec, top_k)
    ranked: list[tuple[str, float]] = []
    for rank_idx in range(top_k):
        node_idx = int(indices[0, rank_idx])
        if node_idx < 0:
            continue
        ranked.append((node_ids[node_idx], float(scores[0, rank_idx])))
    return ranked


def get_or_build_anchor_embedding_cache(
        *,
        label: str,
        nodes: list[AnchorNodeLike],
        anchor_embedding_cache: dict[str, tuple[tuple[tuple[str, str], ...], list[str], np.ndarray, Any | None]],
        fetch_node_embeddings: FetchNodeEmbeddingsFn,
        l2_normalize: Callable[[np.ndarray], np.ndarray],
        faiss_backend: Any | None,
) -> tuple[list[str], np.ndarray, Any | None]:
    if faiss_backend is None or not hasattr(faiss_backend, "IndexFlatIP"):
        raise RuntimeError("FAISS backend with IndexFlatIP is required for anchor embedding search.")

    fingerprint = tuple((node.node_id, node.value) for node in nodes)
    cached = anchor_embedding_cache.get(label)
    if cached is not None and cached[0] == fingerprint:
        return cached[1], cached[2], cached[3]

    vectors_by_id = fetch_node_embeddings(node_ids=[node.node_id for node in nodes], label=label)
    node_ids = [node.node_id for node in nodes if node.node_id in vectors_by_id]
    if node_ids:
        node_vecs = np.vstack([vectors_by_id[node_id] for node_id in node_ids]).astype(np.float32)
        node_vecs = l2_normalize(node_vecs)
    else:
        node_vecs = np.empty((0, 0), dtype=np.float32)

    ann_index: Any | None = None
    if node_vecs.size > 0:
        index = faiss_backend.IndexFlatIP(node_vecs.shape[1])
        index.add(node_vecs)
        ann_index = index

    anchor_embedding_cache[label] = (fingerprint, node_ids, node_vecs, ann_index)
    return node_ids, node_vecs, ann_index


def fetch_anchor_nodes(
        *,
        label: str,
        anchor_nodes_cache: dict[str, list[AnchorNodeT]],
        execute_cypher: ExecuteCypherFn,
        parse_scalar: Callable[[object], object],
        anchor_node_factory: Callable[[str, str, str, str], AnchorNodeT],
) -> list[AnchorNodeT]:
    cached = anchor_nodes_cache.get(label)
    if cached is not None:
        return cached

    if label == "ACTOR":
        cypher = "MATCH (n:ACTOR) RETURN n.id, n.name, n.normalized_key, n.context_text"
    else:
        cypher = "MATCH (n:DETAIL) RETURN n.id, n.value, n.normalized_key, n.context_text"

    rows = execute_cypher(cypher, "id agtype, value agtype, nkey agtype, ctx agtype")

    out: list[AnchorNodeT] = []
    for row in rows:
        node_id = parse_scalar(row[0])
        value = parse_scalar(row[1])
        nkey = parse_scalar(row[2])
        ctx = parse_scalar(row[3])
        if isinstance(node_id, str) and isinstance(value, str) and isinstance(nkey, str):
            out.append(
                anchor_node_factory(
                    node_id,
                    value,
                    nkey,
                    str(ctx) if isinstance(ctx, str) else "",
                )
            )

    anchor_nodes_cache[label] = out
    return out
