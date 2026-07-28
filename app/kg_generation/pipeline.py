from __future__ import annotations

import numpy as np
from tqdm.auto import tqdm

from app.faiss_compat import l2_normalize
from .contracts import EventLinker, EvidenceExtractor, GraphMapper, GraphWriter
from .entity_deduplicator import EntityDeduplicator
from .models import ACTOR_LABEL, DETAIL_LABEL, EVENT_LABEL, GraphNode, KGRunStats, NodeEmbeddingRecord


class KGGenerationPipeline:
    """Coordinates extraction from pgvector table and writing into AGE graph."""

    def __init__(
            self,
            extractor: EvidenceExtractor,
            mapper: GraphMapper,
            writer: GraphWriter,
            deduplicator: EntityDeduplicator | None = None,
            event_linker: EventLinker | None = None,
            embedding_backend=None,
            embedding_model_name: str = "",
            debug: bool = False,
    ) -> None:
        self.extractor = extractor
        self.mapper = mapper
        self.writer = writer
        self.deduplicator = deduplicator
        self.event_linker = event_linker
        self.embedding_backend = embedding_backend
        self.embedding_model_name = embedding_model_name
        self.debug = debug

    def graph_exists(self) -> bool:
        return self.writer.graph_exists()

    def initialize_graph(self, action: str) -> None:
        if action == "drop":
            self.writer.drop_graph()
            self.writer.setup()
            return
        if action == "update":
            self.writer.setup()
            return
        raise ValueError("Unsupported graph initialization action. Use 'update' or 'drop'.")

    def run(self, batch_size: int = 100, limit: int | None = None) -> KGRunStats:
        skip_ids = self.writer.fetch_processed_evidence_ids()
        if skip_ids:
            print(f"Skipping {len(skip_ids)} already-processed evidence record(s).")

        processed_evidence = 0
        created_nodes = 0
        created_edges = 0
        total_evidence = self.extractor.count_evidence(limit=limit, skip_ids=skip_ids)

        cached_nodes: dict[str, list[GraphNode] | None] = {ACTOR_LABEL: None, DETAIL_LABEL: None}

        with tqdm(
                total=total_evidence,
                desc="KG generation",
                unit="evidence",
                dynamic_ncols=True,
        ) as progress_bar:
            for evidence_batch in self.extractor.iter_evidence(
                    batch_size=batch_size, limit=limit, skip_ids=skip_ids
            ):
                nodes, edges = self.mapper.map_evidence(evidence_batch)

                if self.deduplicator is not None:
                    # Lazy-load existing ACTOR/DETAIL nodes for three-layer deduplication (§Graph Construction).
                    for label in (ACTOR_LABEL, DETAIL_LABEL):
                        if cached_nodes[label] is None:
                            cached_nodes[label] = self.writer.fetch_nodes_by_label(label)
                    nodes, edges = self.deduplicator.deduplicate_batch(
                        nodes=nodes,
                        edges=edges,
                        existing_nodes_by_label={
                            ACTOR_LABEL: cached_nodes[ACTOR_LABEL],
                            DETAIL_LABEL: cached_nodes[DETAIL_LABEL],
                        },
                    )

                nodes, embedding_records = self._prepare_nodes_with_embeddings(nodes)
                if embedding_records:
                    self.writer.upsert_node_embeddings(embedding_records)

                written_nodes, written_edges = self.writer.write(nodes=nodes, edges=edges)

                if written_nodes > 0:
                    cached_nodes[ACTOR_LABEL] = None
                    cached_nodes[DETAIL_LABEL] = None

                linked_edges = 0
                if self.event_linker is not None:
                    new_event_ids = [node.node_id for node in nodes if node.label == EVENT_LABEL]
                    linked_edges = self.event_linker.link_new_events(new_event_ids)

                batch_size_actual = len(evidence_batch)
                processed_evidence += batch_size_actual
                created_nodes += written_nodes
                created_edges += written_edges + linked_edges

                progress_bar.update(batch_size_actual)
                progress_bar.set_postfix(nodes=created_nodes, edges=created_edges)
        return KGRunStats.from_counts(
            processed_evidence=processed_evidence,
            created_nodes=created_nodes,
            created_edges=created_edges,
        )

    def _prepare_nodes_with_embeddings(self, nodes: list[GraphNode]) -> tuple[
        list[GraphNode], list[NodeEmbeddingRecord]]:
        if self.embedding_backend is None or not nodes:
            return nodes, []

        indexed_texts: list[tuple[int, str]] = []
        for idx, node in enumerate(nodes):
            text = self._node_text_for_embedding(node)
            if text:
                indexed_texts.append((idx, text))

        if not indexed_texts:
            return nodes, []

        texts = [text for _, text in indexed_texts]
        embeddings = self.embedding_backend.encode(texts, convert_to_numpy=True, show_progress_bar=False).astype(
            np.float32)
        embeddings = l2_normalize(embeddings)

        out_nodes = list(nodes)
        records: list[NodeEmbeddingRecord] = []
        for row_idx, (node_idx, text) in enumerate(indexed_texts):
            node = nodes[node_idx]
            vec = embeddings[row_idx]
            records.append(
                NodeEmbeddingRecord(
                    node_id=node.node_id,
                    node_label=node.label,
                    text=text,
                    embedding=[float(v) for v in vec.tolist()],
                    embedding_model=self.embedding_model_name,
                )
            )

            props = dict(node.properties)
            props["embedding_key"] = node.node_id
            props["embedding_model"] = self.embedding_model_name
            props["embedding_table"] = "graph_node_embeddings"
            out_nodes[node_idx] = GraphNode(label=node.label, node_id=node.node_id, properties=props)

        return out_nodes, records

    @staticmethod
    def _node_text_for_embedding(node: GraphNode) -> str:
        props = node.properties
        for key in ("name", "value", "text", "iso_datetime"):
            value = props.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        if isinstance(props.get("id"), str):
            return str(props["id"]).strip()
        return ""
