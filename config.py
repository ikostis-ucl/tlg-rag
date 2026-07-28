from __future__ import annotations

from dataclasses import dataclass

import configargparse
from dotenv import load_dotenv

load_dotenv(dotenv_path="assets/env/.env")

STRATEGY_GRAPH_SUFFIXES: dict[str, str] = {
    "thread_cluster": "tegl",
}


@dataclass(frozen=True)
class KGGenerationConfig:
    # ── Database ───────────────────────────────────────────────────────────────
    postgres_db: str
    postgres_user: str
    postgres_password: str
    postgres_host: str
    postgres_port: str

    # ── Collection / dataset ───────────────────────────────────────────────────
    collection_name: str
    dataset_type: str

    # ── KG generation (run_kg_generation.py) ──────────────────────────────────
    graph_name: str
    batch_size: int
    limit: int | None
    debug: bool

    # ── Embedding ─────────────────────────────────────────────────────────────
    embedding_model: str
    model_cache_dir: str

    # ── LLM (Groq) ────────────────────────────────────────────────────────────
    groq_api_key: str | None
    llm_model: str
    llm_seed: int
    event_splitting_model: str
    dedup_llm_model: str

    # ── EVENT linking (EVENT->EVENT relations) ────────────────────────────────
    event_linking_strategy: str
    event_link_relation_judge_band_low: float
    event_link_stable_restatement_similarity: float
    event_link_max_predecessors: int
    event_link_thread_attach_threshold: float
    event_link_llm_model: str

    # ── Ablation (only active when ablation_mode=True) ────────────────────────
    ablation_mode: bool
    abl_no_thread_isolation: bool
    abl_uniform_relations: bool
    abl_no_relation_judge: bool
    abl_no_dedup_judge: bool

    # ── Inference pipeline ────────────────────────────────────────────────────
    retriever_mode: str
    local_top_k: int
    mode: str | None

    @property
    def connection_string(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@dataclass(frozen=True)
class InferenceConfig:
    # ── Database ───────────────────────────────────────────────────────────────
    postgres_db: str
    postgres_user: str
    postgres_password: str
    postgres_host: str
    postgres_port: str

    # ── Collection / graph ────────────────────────────────────────────────────
    collection_name: str
    graph_name: str | None

    # ── Embedding ─────────────────────────────────────────────────────────────
    embedding_model: str
    model_cache_dir: str

    # ── LLM (Groq) ────────────────────────────────────────────────────────────
    groq_api_key: str | None
    llm_model: str
    llm_seed: int

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retriever_mode: str
    local_top_k: int

    # ── Retrieval ranking (paper Eq. 1: mu_sem * s_sem + mu_time * s_time) ─────
    retrieval_mu_sem: float
    retrieval_mu_time: float
    retrieval_time_decay_sigma_days: float

    # ── Output ────────────────────────────────────────────────────────────────
    output_subdir: str | None

    # ── Ablation (only active when ablation_mode=True) ────────────────────────
    ablation_mode: bool
    abl_no_boundary_selection: bool
    abl_no_anchor_judge: bool

    # ── Runtime ───────────────────────────────────────────────────────────────
    mode: str
    query: str | None
    limit: int
    test_size_pct: float
    debug: bool

    # ── Visualization / Animation ──────────────────────────────────────────────
    enable_animation: bool
    animation_output_dir: str | None
    animation_format: str
    animation_render_mode: str
    slice_ks: str = "15,10,5"
    gen_models: str = "llama-3.3-70b-versatile,llama-3.1-8b-instant"

    @property
    def connection_string(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


def uses_strategy_graph_suffix(postgres_db: str, collection_name: str, dataset_type: str) -> bool:
    normalized_db = postgres_db.strip().lower()
    normalized_collection = collection_name.strip().lower()
    normalized_dataset = dataset_type.strip().lower()

    if normalized_db == "hoh_qa_s":
        return True
    if normalized_collection == "hoh_qa_s_collection":
        return True
    return normalized_dataset == "hoh" and normalized_collection.endswith("_s_collection")


def get_graph_name_candidates(
        postgres_db: str,
        collection_name: str,
        event_linking_strategy: str,
        dataset_type: str,
        explicit_graph_name: str | None = None,
) -> list[str]:
    base_graph_name = f"{collection_name}_graph"
    candidates: list[str] = []

    if explicit_graph_name:
        candidates.append(explicit_graph_name)

    if uses_strategy_graph_suffix(postgres_db=postgres_db, collection_name=collection_name, dataset_type=dataset_type):
        suffix = STRATEGY_GRAPH_SUFFIXES.get(event_linking_strategy.strip().lower())
        if suffix:
            candidates.append(f"{base_graph_name}_{suffix}")

    candidates.append(base_graph_name)

    unique_candidates: list[str] = []
    for candidate in candidates:
        if candidate not in unique_candidates:
            unique_candidates.append(candidate)
    return unique_candidates


def resolve_graph_name(
        postgres_db: str,
        collection_name: str,
        event_linking_strategy: str,
        dataset_type: str,
        explicit_graph_name: str | None = None,
) -> str:
    return get_graph_name_candidates(
        postgres_db=postgres_db,
        collection_name=collection_name,
        event_linking_strategy=event_linking_strategy,
        dataset_type=dataset_type,
        explicit_graph_name=explicit_graph_name,
    )[0]


def get_kg_generation_config() -> KGGenerationConfig:
    parser = configargparse.ArgParser(
        default_config_files=["config.ini"],
        description="Knowledge graph generation configuration",
    )

    # Parity with config.py database arguments.
    parser.add_argument("--postgres-db", env_var="POSTGRES_DB", required=True, help="PostgreSQL database name")
    parser.add_argument("--postgres-user", env_var="POSTGRES_USER", required=True, help="PostgreSQL username")
    parser.add_argument("--postgres-password", env_var="POSTGRES_PASSWORD", required=True, help="PostgreSQL password")
    parser.add_argument("--postgres-host", env_var="POSTGRES_HOST", default="localhost", help="PostgreSQL host")
    parser.add_argument("--postgres-port", env_var="POSTGRES_PORT", default="5432", help="PostgreSQL port")

    parser.add_argument(
        "--collection-name",
        env_var="COLLECTION_NAME",
        default="documents",
        help="Vector store collection name",
    )
    parser.add_argument(
        "--dataset-type",
        env_var="DATASET_TYPE",
        choices=["auto", "hoh", "mhqa", "conmm"],
        default="auto",
        help="Dataset parser to use for graph ingestion",
    )

    # ── KG generation ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--graph-name",
        env_var="AGE_GRAPH_NAME",
        default=None,
        help=(
            "Apache AGE graph name override "
            "(default: inferred from collection and, for HoH-S, event-linking strategy)"
        ),
    )
    parser.add_argument("--batch-size", env_var="KG_BATCH_SIZE", type=int, default=1, help="Rows per batch")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on processed rows")
    parser.add_argument(
        "--debug",
        env_var="KG_DEBUG",
        action="store_true",
        help="Enable verbose graph-generation debug logs",
    )

    # ── Embedding ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "--embedding-model",
        env_var="EMBEDDING_MODEL",
        default="Qwen/Qwen3-Embedding-0.6B",
        help="Embedding model for query encoding; must match ingestion model",
    )
    parser.add_argument(
        "--model-cache-dir",
        env_var="MODEL_CACHE_DIR",
        default="assets/model_cache",
        help="Local directory for HuggingFace model cache",
    )

    # ── LLM / Groq ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--groq-api-key",
        env_var="GROQ_API_KEY",
        default=None,
        help="Groq API key for LLM calls (event splitting and answer generation)",
    )
    parser.add_argument(
        "--llm-model",
        env_var="LLM_MODEL",
        default="llama-3.3-70b-versatile",
        help="LLM model name for answer generation",
    )
    parser.add_argument(
        "--llm-seed",
        env_var="LLM_SEED",
        type=int,
        default=42,
        help="Deterministic random seed for Groq LLM calls",
    )
    parser.add_argument(
        "--event-splitting-model",
        env_var="EVENT_SPLITTING_MODEL",
        default="llama-3.1-8b-instant",
        help="Groq model for event splitting (can use smaller model due to iterative loop)",
    )
    parser.add_argument(
        "--dedup-llm-model",
        env_var="DEDUP_LLM_MODEL",
        default="llama-3.1-8b-instant",
        help="Groq model used as LLM-as-a-judge for borderline entity deduplication",
    )

    # ── EVENT linking strategy (A/B test) ─────────────────────────────────────
    parser.add_argument(
        "--event-linking-strategy",
        env_var="EVENT_LINKING_STRATEGY",
        choices=["thread_cluster"],
        default="thread_cluster",
        help="How EVENT nodes are anchored before creating SUPERSEDES/AMENDED_BY/STABLE_WITH edges",
    )
    parser.add_argument(
        "--event-link-relation-judge-band-low",
        env_var="EVENT_LINK_RELATION_JUDGE_BAND_LOW",
        type=float,
        default=0.80,
        help="Cosine floor above which the LLM relation judge is consulted for a "
             "no-numeric-delta pair; below it the pair defaults to SUPERSEDES",
    )
    parser.add_argument(
        "--event-link-stable-restatement-similarity",
        env_var="EVENT_LINK_STABLE_RESTATEMENT_SIMILARITY",
        type=float,
        default=0.92,
        help="Cosine at/above which a no-numeric-delta pair is labeled STABLE_WITH as a "
             "restatement of the same fact (checked after the numeric-delta test)",
    )
    parser.add_argument(
        "--event-link-max-predecessors",
        env_var="EVENT_LINK_MAX_PREDECESSORS",
        type=int,
        default=3,
        help="Maximum number of disconnected event components a new EVENT may attach to",
    )
    parser.add_argument(
        "--event-link-thread-attach-threshold",
        env_var="EVENT_LINK_THREAD_ATTACH_THRESHOLD",
        type=float,
        default=0.80,
        help="Cosine similarity at/above which an event joins an existing subject "
             "thread (thread_cluster strategy); below it starts a new thread",
    )
    parser.add_argument(
        "--event-link-llm-model",
        env_var="EVENT_LINK_LLM_MODEL",
        default="llama-3.1-8b-instant",
        help="Groq model for borderline anchor/relation judgments during EVENT linking",
    )
    # ── Ablation (graph-construction; only active with --ablation-mode) ───────
    parser.add_argument(
        "--ablation-mode",
        env_var="ABLATION_MODE",
        action="store_true",
        help="Enable ablation mode; per-component --abl-* flags are honored only when this is set",
    )
    parser.add_argument(
        "--abl-no-thread-isolation",
        env_var="ABL_NO_THREAD_ISOLATION",
        action="store_true",
        help="Ablation: anchor events over all candidates, ignoring subject-thread partitioning",
    )
    parser.add_argument(
        "--abl-uniform-relations",
        env_var="ABL_UNIFORM_RELATIONS",
        action="store_true",
        help="Ablation: label every temporally-valid event pair STABLE_WITH (no SUPERSEDES/AMENDED_BY)",
    )
    parser.add_argument(
        "--abl-no-relation-judge",
        env_var="ABL_NO_RELATION_JUDGE",
        action="store_true",
        help="Ablation: never call the LLM relation judge; borderline pairs use the deterministic default",
    )
    parser.add_argument(
        "--abl-no-dedup-judge",
        env_var="ABL_NO_DEDUP_JUDGE",
        action="store_true",
        help="Ablation: skip the LLM entity-deduplication judge; keep threshold-only merges",
    )

    # ── Inference runtime ─────────────────────────────────────────────────────
    parser.add_argument(
        "--retriever-mode",
        env_var="RETRIEVER_MODE",
        choices=["local"],
        default="local",
        help="Retriever mode selector",
    )
    parser.add_argument(
        "--local-top-k",
        env_var="LOCAL_TOP_K",
        type=int,
        default=5,
        help="Top-k results returned by the local retriever after semantic re-ranking",
    )
    parser.add_argument(
        "--mode",
        env_var="INFERENCE_MODE",
        choices=["interactive", "random", "benchmark"],
        default=None,
        help="Inference execution mode",
    )

    args, _ = parser.parse_known_args()

    graph_name = resolve_graph_name(
        postgres_db=args.postgres_db,
        collection_name=args.collection_name,
        event_linking_strategy=args.event_linking_strategy,
        dataset_type=args.dataset_type,
        explicit_graph_name=args.graph_name,
    )

    return KGGenerationConfig(
        postgres_db=args.postgres_db,
        postgres_user=args.postgres_user,
        postgres_password=args.postgres_password,
        postgres_host=args.postgres_host,
        postgres_port=args.postgres_port,
        collection_name=args.collection_name,
        dataset_type=args.dataset_type,
        graph_name=graph_name,
        batch_size=args.batch_size,
        limit=args.limit,
        debug=args.debug,
        embedding_model=args.embedding_model,
        model_cache_dir=args.model_cache_dir,
        groq_api_key=args.groq_api_key,
        llm_model=args.llm_model,
        llm_seed=args.llm_seed,
        event_splitting_model=args.event_splitting_model,
        dedup_llm_model=args.dedup_llm_model,
        event_linking_strategy=args.event_linking_strategy,
        event_link_relation_judge_band_low=args.event_link_relation_judge_band_low,
        event_link_stable_restatement_similarity=args.event_link_stable_restatement_similarity,
        event_link_max_predecessors=args.event_link_max_predecessors,
        event_link_thread_attach_threshold=args.event_link_thread_attach_threshold,
        event_link_llm_model=args.event_link_llm_model,
        ablation_mode=args.ablation_mode,
        abl_no_thread_isolation=args.abl_no_thread_isolation,
        abl_uniform_relations=args.abl_uniform_relations,
        abl_no_relation_judge=args.abl_no_relation_judge,
        abl_no_dedup_judge=args.abl_no_dedup_judge,
        retriever_mode=args.retriever_mode,
        local_top_k=args.local_top_k,
        mode=args.mode,
    )


def get_inference_config() -> InferenceConfig:
    parser = configargparse.ArgParser(
        default_config_files=["config.ini"],
        description="GraphRAG inference runner",
    )

    parser.add_argument("--query", default=None, help="Initial query for interactive mode")
    parser.add_argument(
        "--mode",
        env_var="INFERENCE_MODE",
        choices=["interactive", "random", "benchmark"],
        default="interactive",
        help="Inference execution mode",
    )
    parser.add_argument(
        "--limit",
        env_var="INFERENCE_LIMIT",
        type=int,
        default=10,
        help="Max queries for random mode",
    )
    parser.add_argument(
        "--debug",
        env_var="DEBUG",
        action="store_true",
        help="Enable debug mode (disables query deduplication for *debug* collections)",
    )

    # ── Database ───────────────────────────────────────────────────────────────
    parser.add_argument("--postgres-db", env_var="POSTGRES_DB", required=True, help="PostgreSQL database name")
    parser.add_argument("--postgres-user", env_var="POSTGRES_USER", required=True, help="PostgreSQL username")
    parser.add_argument("--postgres-password", env_var="POSTGRES_PASSWORD", required=True, help="PostgreSQL password")
    parser.add_argument("--postgres-host", env_var="POSTGRES_HOST", default="localhost", help="PostgreSQL host")
    parser.add_argument("--postgres-port", env_var="POSTGRES_PORT", default="5432", help="PostgreSQL port")

    # ── Collection / graph ────────────────────────────────────────────────────
    parser.add_argument(
        "--collection-name",
        env_var="COLLECTION_NAME",
        default="documents",
        help="Vector table collection name",
    )
    parser.add_argument(
        "--graph-name",
        env_var="AGE_GRAPH_NAME",
        default=None,
        help="Apache AGE graph name",
    )

    # ── Embedding ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "--embedding-model",
        env_var="EMBEDDING_MODEL",
        default="Qwen/Qwen3-Embedding-0.6B",
        help="Embedding model (must match ingestion model)",
    )
    parser.add_argument(
        "--model-cache-dir",
        env_var="MODEL_CACHE_DIR",
        default="assets/model_cache",
        help="Local HuggingFace model cache directory",
    )

    # ── LLM / Groq ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--groq-api-key",
        env_var="GROQ_API_KEY",
        default=None,
        help="Groq API key for LLM calls",
    )
    parser.add_argument(
        "--llm-model",
        env_var="LLM_MODEL",
        default="llama-3.3-70b-versatile",
        help="LLM model name for answer generation",
    )
    parser.add_argument(
        "--llm-seed",
        env_var="LLM_SEED",
        type=int,
        default=42,
        help="Deterministic random seed for Groq LLM calls",
    )

    # ── Retrieval ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "--retriever-mode",
        env_var="RETRIEVER_MODE",
        choices=["local"],
        default="local",
        help="Retriever mode selector",
    )
    parser.add_argument(
        "--local-top-k",
        env_var="LOCAL_TOP_K",
        type=int,
        default=5,
        help="Top-k for local retriever",
    )
    parser.add_argument(
        "--test-size-pct",
        env_var="TEST_SIZE_PCT",
        type=float,
        default=15.0,
        help="Benchmark sample percentage in [0.1, 100.0]",
    )

    # ── Retrieval ranking (paper Eq. 1) ───────────────────────────────────────
    parser.add_argument(
        "--retrieval-mu-sem",
        env_var="RETRIEVAL_MU_SEM",
        type=float,
        default=0.6,
        help="Weight of the semantic term in the boundary-event ranking score (paper Eq. 1)",
    )
    parser.add_argument(
        "--retrieval-mu-time",
        env_var="RETRIEVAL_MU_TIME",
        type=float,
        default=0.4,
        help="Weight of the temporal-proximity term in the boundary-event ranking score (paper Eq. 1)",
    )
    parser.add_argument(
        "--retrieval-time-decay-sigma-days",
        env_var="RETRIEVAL_TIME_DECAY_SIGMA_DAYS",
        type=float,
        default=365.0,
        help="Sigma (in days) of the exponential temporal-decay in the ranking score",
    )

    # ── Output ────────────────────────────────────────────────────────────────
    parser.add_argument(
        "--output-subdir",
        env_var="OUTPUT_SUBDIR",
        default=None,
        help="Subdirectory under data/output/ for results (default: the collection name)",
    )

    # ── Ablation (retrieval; only active with --ablation-mode) ────────────────
    parser.add_argument(
        "--ablation-mode",
        env_var="ABLATION_MODE",
        action="store_true",
        help="Enable ablation mode; per-component --abl-* flags are honored only when this is set",
    )
    parser.add_argument(
        "--abl-no-boundary-selection",
        env_var="ABL_NO_BOUNDARY_SELECTION",
        action="store_true",
        help="Ablation: skip chain-boundary collapse; rank all candidate events (full history)",
    )
    parser.add_argument(
        "--abl-no-anchor-judge",
        env_var="ABL_NO_ANCHOR_JUDGE",
        action="store_true",
        help="Ablation: disable the query-time LLM anchor-resolution judge",
    )

    # ── Visualization / Animation ─────────────────────────────────────────────
    parser.add_argument(
        "--enable-animation",
        env_var="ENABLE_ANIMATION",
        action="store_true",
        help="Capture and animate retrieval process (only works with --limit 1 in random mode)",
    )
    parser.add_argument(
        "--animation-output-dir",
        env_var="ANIMATION_OUTPUT_DIR",
        default="data/output/animations",
        help="Output directory for animation artifacts",
    )
    parser.add_argument(
        "--animation-format",
        env_var="ANIMATION_FORMAT",
        choices=["gif", "mp4"],
        default="gif",
        help="Animation output format (gif or mp4; mp4 requires ffmpeg)",
    )
    parser.add_argument(
        "--animation-render-mode",
        env_var="ANIMATION_RENDER_MODE",
        choices=["auto", "player", "step"],
        default="auto",
        help=(
            "Animation rendering strategy: "
            "'player' = direct capture from HTML steps, "
            "'step' = per-step PNG/SVG conversion, "
            "'auto' = try player then fallback to step"
        ),
    )

    parser.add_argument("--slice-ks", default="15,10,5",
                        help="Generator context sizes to slice retrieved evidence to.")
    parser.add_argument("--gen-models",
                        default="llama-3.3-70b-versatile,llama-3.1-8b-instant",
                        help="Comma-separated Groq generator models; benchmark replays generation for each.")

    args, _ = parser.parse_known_args()

    return InferenceConfig(
        postgres_db=args.postgres_db,
        postgres_user=args.postgres_user,
        postgres_password=args.postgres_password,
        postgres_host=args.postgres_host,
        postgres_port=args.postgres_port,
        collection_name=args.collection_name,
        graph_name=args.graph_name,
        embedding_model=args.embedding_model,
        model_cache_dir=args.model_cache_dir,
        groq_api_key=args.groq_api_key,
        llm_model=args.llm_model,
        llm_seed=args.llm_seed,
        retriever_mode=args.retriever_mode,
        local_top_k=args.local_top_k,
        retrieval_mu_sem=args.retrieval_mu_sem,
        retrieval_mu_time=args.retrieval_mu_time,
        retrieval_time_decay_sigma_days=args.retrieval_time_decay_sigma_days,
        output_subdir=args.output_subdir,
        slice_ks=args.slice_ks,
        gen_models=args.gen_models,
        ablation_mode=args.ablation_mode,
        abl_no_boundary_selection=args.abl_no_boundary_selection,
        abl_no_anchor_judge=args.abl_no_anchor_judge,
        mode=args.mode,
        query=args.query,
        limit=args.limit,
        test_size_pct=args.test_size_pct,
        debug=args.debug,
        enable_animation=args.enable_animation,
        animation_output_dir=args.animation_output_dir,
        animation_format=args.animation_format,
        animation_render_mode=args.animation_render_mode,
    )
