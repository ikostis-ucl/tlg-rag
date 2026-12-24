"""Shared base class for graph retrievers."""
from __future__ import annotations

import gc
from typing import Any

import numpy as np
import psycopg
import torch
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from app.faiss_compat import faiss, l2_normalize
from app.kg_generation.utils import validate_sql_identifier
from .age_query_engine import AgeQueryEngine
from .retriever_utils import (
    AnchorNode,
    fetch_anchor_nodes,
    find_anchor_ids,
    get_or_build_anchor_embedding_cache,
    rank_anchor_candidates,
    validate_faiss_backend,
)

validate_faiss_backend()


def _parse_vector_text(value: str) -> np.ndarray:
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if not text.strip():
        return np.empty((0,), dtype=np.float32)
    return np.fromstring(text, sep=",", dtype=np.float32)


class _BaseRetriever:
    """Shared retriever infrastructure.

    Provides anchor-matching, embedding caching, embedding/judge model lazy init,
    node-embedding fetch, and LLM-judge functionality used by both subclasses.
    """

    def __init__(
            self,
            connection_string: str,
            graph_name: str,
            collection_name: str,
            embedding_model: str,
            model_cache_dir: str,
            top_k: int,
            groq_api_key: str | None,
            llm_model: str,
            llm_seed: int = 42,
            sim_high: float = 0.95,
            sim_low: float = 0.80,
    ) -> None:
        self.connection_string = connection_string
        self.graph_name = graph_name
        self.collection_name = validate_sql_identifier(collection_name, "collection_name")
        self.embedding_model = embedding_model
        self.model_cache_dir = model_cache_dir
        self.top_k = top_k
        self.groq_api_key = groq_api_key
        self.llm_model = llm_model
        self.llm_seed = llm_seed
        self._sim_high = sim_high
        self._sim_low = sim_low
        self._embedding_model_instances: dict[str, SentenceTransformer] = {}
        self._judge_model_instance: ChatGroq | None = None
        self._anchor_nodes_cache: dict[str, list[AnchorNode]] = {}
        self._anchor_embedding_cache: dict[
            str, tuple[tuple[tuple[str, str], ...], list[str], np.ndarray, Any | None]
        ] = {}
        self._event_embedding_cache: tuple[list[str], np.ndarray, Any | None] | None = None
        self._embedding_query_device_override: str | None = None
        self._embedding_runtime_preferred_device: str | None = None
        self._embedding_allow_cpu_fallback_on_oom = True
        # Ablation switch, set by subclasses; when True the LLM anchor judge is skipped.
        self._ablation_disable_anchor_judge = False

    def _find_anchor_ids(self, label: str, entity_strings: list[str]) -> list[str]:
        return find_anchor_ids(
            label=label,
            entity_strings=entity_strings,
            fetch_anchor_nodes=self._fetch_anchor_nodes,
            rank_anchor_candidates=self._rank_anchor_candidates,
            llm_judges_same_entity=self._llm_judges_same_entity,
            sim_high=self._sim_high,
            sim_low=self._sim_low,
        )

    def _fetch_anchor_nodes(self, label: str) -> list[AnchorNode]:
        return fetch_anchor_nodes(
            label=label,
            anchor_nodes_cache=self._anchor_nodes_cache,
            execute_cypher=self._engine().execute,
            parse_scalar=AgeQueryEngine.parse_scalar,
            anchor_node_factory=lambda node_id, value, nkey, ctx: AnchorNode(
                node_id=node_id,
                value=value,
                normalized_key=nkey,
                context_text=ctx,
            ),
        )

    def _rank_anchor_candidates(
            self,
            query_entity: str,
            nodes: list[AnchorNode],
            *,
            label: str,
    ) -> list[tuple[str, float]]:
        return rank_anchor_candidates(
            query_entity=query_entity,
            nodes=nodes,
            label=label,
            encode_texts=self._encode_texts,
            l2_normalize=l2_normalize,
            get_or_build_anchor_embedding_cache=self._get_or_build_anchor_embedding_cache,
            faiss_backend=faiss,
        )

    def _get_or_build_anchor_embedding_cache(
            self,
            *,
            label: str,
            nodes: list[AnchorNode],
    ) -> tuple[list[str], np.ndarray, Any | None]:
        return get_or_build_anchor_embedding_cache(
            label=label,
            nodes=nodes,
            anchor_embedding_cache=self._anchor_embedding_cache,
            fetch_node_embeddings=self._fetch_node_embeddings,
            l2_normalize=l2_normalize,
            faiss_backend=faiss,
        )

    def _fetch_node_embeddings(self, *, node_ids: list[str], label: str) -> dict[str, np.ndarray]:
        if not node_ids:
            return {}

        query = """
                SELECT node_id, embedding::text
                FROM graph_node_embeddings
                WHERE graph_name = %s
                  AND embedding_model = %s
                  AND node_label = %s
                  AND node_id = ANY (%s) \
                """
        params = (self.graph_name, self.embedding_model, label, node_ids)
        out: dict[str, np.ndarray] = {}
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                rows = cur.fetchall()

        for node_id, embedding_text in rows:
            if not isinstance(node_id, str) or not isinstance(embedding_text, str):
                continue
            vec = _parse_vector_text(embedding_text)
            if vec.size > 0:
                out[node_id] = vec
        return out

    def _llm_judges_same_entity(
            self, query_entity: str, candidate_value: str, candidate_context: str, label: str
    ) -> bool:
        if self._ablation_disable_anchor_judge:
            return False
        if not self.groq_api_key:
            return False

        system_prompt = (
            "You are a strict entity deduplication judge. Reply with only YES or NO. "
            "Return YES only when both mentions clearly refer to the same real-world entity."
        )
        user_prompt = (
            f"Entity type: {label}\n"
            f"Mention A: {query_entity}\n"
            f"Mention B: {candidate_value}\n"
            f"Context B: {candidate_context or '(no context)'}\n"
            "Are A and B the same entity?"
        )
        try:
            response = self._get_judge_model().invoke([("system", system_prompt), ("human", user_prompt)])
            content = response.content if isinstance(response.content, str) else str(response.content)
            verdict = content.strip().upper().startswith("YES")
        except Exception:
            verdict = False

        if getattr(self, "_debug_enabled", False):
            tqdm.write(
                f"[INF-DEBUG][ANCHOR-JUDGE] '{query_entity}' vs '{candidate_value}' "
                f"ctx='{candidate_context}' label={label} verdict={'YES' if verdict else 'NO'}"
            )
        return verdict

    def _fetch_event_embedding_index(self) -> tuple[list[str], np.ndarray, Any | None]:
        """Load all EVENT node embeddings into a session-cached FAISS IndexFlatIP.

        Returns (node_ids, matrix, faiss_index). The index is None when no embeddings exist.
        """
        if self._event_embedding_cache is not None:
            return self._event_embedding_cache

        sql = """
            SELECT node_id, embedding::text
            FROM graph_node_embeddings
            WHERE graph_name = %s
              AND embedding_model = %s
              AND node_label = 'EVENT'
        """
        node_ids: list[str] = []
        vecs: list[np.ndarray] = []
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (self.graph_name, self.embedding_model))
                rows = cur.fetchall()

        for node_id, emb_text in rows:
            if not isinstance(node_id, str) or not isinstance(emb_text, str):
                continue
            vec = _parse_vector_text(emb_text)
            if vec.size > 0:
                node_ids.append(node_id)
                vecs.append(vec)

        if not node_ids:
            self._event_embedding_cache = ([], np.empty((0, 0), dtype=np.float32), None)
            return self._event_embedding_cache

        mat = np.vstack(vecs).astype(np.float32)
        mat = l2_normalize(mat)
        ann: Any = faiss.IndexFlatIP(mat.shape[1])
        ann.add(mat)
        self._event_embedding_cache = (node_ids, mat, ann)
        return self._event_embedding_cache

    def _engine(self) -> AgeQueryEngine:
        return AgeQueryEngine(self.connection_string, self.graph_name)

    @staticmethod
    def _default_embedding_device() -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _recover_from_cuda_oom() -> None:
        gc.collect()
        if not torch.cuda.is_available():
            return
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except RuntimeError:
            pass

    def _begin_embedding_query(self) -> None:
        self._embedding_query_device_override = None

    def _end_embedding_query(self) -> None:
        self._embedding_query_device_override = None

    def set_embedding_runtime_policy(
            self,
            *,
            preferred_device: str | None = None,
            allow_cpu_fallback_on_oom: bool = True,
    ) -> None:
        normalized_device = preferred_device.strip().lower() if isinstance(preferred_device, str) else None
        if normalized_device not in {None, "cpu", "cuda"}:
            raise ValueError("preferred_device must be one of: None, 'cpu', 'cuda'")
        self._embedding_runtime_preferred_device = normalized_device
        self._embedding_allow_cpu_fallback_on_oom = allow_cpu_fallback_on_oom

    def reset_embedding_runtime_policy(self) -> None:
        self._embedding_runtime_preferred_device = None
        self._embedding_allow_cpu_fallback_on_oom = True

    def _get_embedding_model(self, *, device: str | None = None) -> SentenceTransformer:
        resolved_device = (device or self._default_embedding_device()).strip().lower()
        if resolved_device not in self._embedding_model_instances:
            self._embedding_model_instances[resolved_device] = SentenceTransformer(
                self.embedding_model,
                cache_folder=self.model_cache_dir,
                device=resolved_device,
            )
        return self._embedding_model_instances[resolved_device]

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        preferred_device = (
                self._embedding_query_device_override
                or self._embedding_runtime_preferred_device
                or self._default_embedding_device()
        )
        try:
            model = self._get_embedding_model(device=preferred_device)
            return model.encode(texts, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        except torch.OutOfMemoryError:
            if preferred_device != "cuda":
                raise
            if not self._embedding_allow_cpu_fallback_on_oom:
                raise
            self._embedding_query_device_override = "cpu"
            self._recover_from_cuda_oom()
            cpu_model = self._get_embedding_model(device="cpu")
            return cpu_model.encode(texts, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def _get_judge_model(self) -> ChatGroq:
        if self._judge_model_instance is None:
            self._judge_model_instance = ChatGroq(
                model=self.llm_model,
                api_key=self.groq_api_key,
                temperature=0.0,
                model_kwargs={"seed": self.llm_seed},
            )
        return self._judge_model_instance
