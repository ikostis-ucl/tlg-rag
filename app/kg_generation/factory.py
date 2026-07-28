from __future__ import annotations

from sentence_transformers import SentenceTransformer

from .age_writer import AgeGraphWriter
from .entity_deduplicator import EntityDeduplicator
from .event_linking.core import RelationshipCreator
from .event_linking.service import PostWriteEventLinker
from .event_linking.thread_cluster_strategy import ThreadClusterAnchorDetector
from .mappers import DatasetParserMapper
from .parsers import ConMMParser, HoHParser, MHQAParser
from .pipeline import KGGenerationPipeline
from .postgres_extractor import PostgresEvidenceExtractor
from .utils import validate_sql_identifier


def _select_parser(collection_name: str, dataset_type: str, groq_api_key: str | None, llm_model: str,
                   event_splitting_model: str, llm_seed: int = 42, debug: bool = False):
    dataset = dataset_type.lower()
    name = collection_name.lower()

    if dataset == "auto":
        if "hoh" in name:
            dataset = "hoh"
        elif "multihop" in name or "mhqa" in name:
            dataset = "mhqa"
        elif "meeting" in name or "conmm" in name:
            dataset = "conmm"
        else:
            dataset = "hoh"

    kwargs = dict(collection_name=collection_name, groq_api_key=groq_api_key, llm_model=llm_model,
                  event_splitting_model=event_splitting_model, llm_seed=llm_seed, debug=debug)
    if dataset == "hoh":
        return HoHParser(**kwargs)
    if dataset == "mhqa":
        return MHQAParser(**kwargs)
    if dataset == "conmm":
        return ConMMParser(**kwargs)

    raise ValueError("Unsupported dataset_type. Use one of: auto, hoh, mhqa, conmm.")


def build_kg_generation_pipeline(
        connection_string: str,
        collection_name: str,
        graph_name: str,
        dataset_type: str = "auto",
        groq_api_key: str | None = None,
        llm_model: str = "llama-3.3-70b-versatile",
        llm_seed: int = 42,
        event_splitting_model: str = "llama-3.1-8b-instant",
        embedding_model: str = "Qwen/Qwen3-Embedding-0.6B",
        model_cache_dir: str = "assets/model_cache",
        dedup_llm_model: str = "llama-3.1-8b-instant",
        event_linking_strategy: str = "thread_cluster",
        event_link_relation_judge_band_low: float = 0.80,
        event_link_stable_restatement_similarity: float = 0.92,
        event_link_max_predecessors: int = 3,
        event_link_thread_attach_threshold: float = 0.80,
        event_link_llm_model: str = "llama-3.1-8b-instant",
        abl_no_thread_isolation: bool = False,
        abl_uniform_relations: bool = False,
        abl_no_relation_judge: bool = False,
        abl_no_dedup_judge: bool = False,
        debug: bool = False,
) -> KGGenerationPipeline:
    validate_sql_identifier(collection_name, "collection_name")
    validate_sql_identifier(graph_name, "graph_name")

    extractor = PostgresEvidenceExtractor(connection_string=connection_string, collection_name=collection_name)
    parser = _select_parser(
        collection_name=collection_name,
        dataset_type=dataset_type,
        groq_api_key=groq_api_key,
        llm_model=llm_model,
        event_splitting_model=event_splitting_model,
        llm_seed=llm_seed,
        debug=debug,
    )
    mapper = DatasetParserMapper(parser=parser)
    embedding_backend = SentenceTransformer(embedding_model, cache_folder=model_cache_dir)
    writer = AgeGraphWriter(
        connection_string=connection_string,
        graph_name=graph_name,
        embedding_dim=embedding_backend.get_sentence_embedding_dimension(),
    )
    deduplicator = EntityDeduplicator(
        embedding_model=embedding_model,
        model_cache_dir=model_cache_dir,
        groq_api_key=groq_api_key,
        dedup_llm_model=dedup_llm_model,
        llm_seed=llm_seed,
        embedding_backend=embedding_backend,
        debug=debug,
        abl_no_dedup_judge=abl_no_dedup_judge,
    )

    strategy_name = event_linking_strategy.lower().strip()
    relationship_creator = RelationshipCreator(
        embedding_model=embedding_model,
        model_cache_dir=model_cache_dir,
        max_predecessors=event_link_max_predecessors,
        relation_judge_band_low=event_link_relation_judge_band_low,
        stable_restatement_similarity=event_link_stable_restatement_similarity,
        groq_api_key=groq_api_key,
        relation_llm_model=event_link_llm_model,
        llm_seed=llm_seed,
        embedding_backend=embedding_backend,
        debug=debug,
        abl_uniform_relations=abl_uniform_relations,
        abl_no_relation_judge=abl_no_relation_judge,
    )
    if strategy_name == "thread_cluster":
        anchor_detector = ThreadClusterAnchorDetector(
            max_predecessors=event_link_max_predecessors,
            thread_attach_threshold=event_link_thread_attach_threshold,
            embedding_model=embedding_model,
            model_cache_dir=model_cache_dir,
            embedding_backend=embedding_backend,
            debug=debug,
            abl_no_thread_isolation=abl_no_thread_isolation,
        )
    else:
        raise ValueError("Unsupported event_linking_strategy. Use: thread_cluster.")

    event_linker = PostWriteEventLinker(
        writer=writer,
        anchor_detector=anchor_detector,
        relationship_creator=relationship_creator,
        debug=debug,
    )

    return KGGenerationPipeline(
        extractor=extractor,
        mapper=mapper,
        writer=writer,
        deduplicator=deduplicator,
        event_linker=event_linker,
        embedding_backend=embedding_backend,
        embedding_model_name=embedding_model,
        debug=debug,
    )
