from __future__ import annotations

import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm

from app.inference import (
    AnswerGenerator,
    LocalRetriever,
    QueryEntityExtractor,
    QueryFeeder,
    QueryPipelineInput,
    format_output_record,
    process_query,
)
from app.inference.pipeline import retrieve_for_query, generate_answer_for
from app.inference.models import QueryPipelineArtifacts
from config import InferenceConfig, get_inference_config


_PROJECT_ROOT = Path(__file__).resolve().parent


def _dataset_name(collection_name: str) -> str:
    normalized = collection_name.lower()
    if "multihop" in normalized or "mhqa" in normalized:
        return "mhqa"
    if "meeting" in normalized or "conmm" in normalized:
        return "conmm"
    if "hoh" in normalized:
        return "hoh"
    return collection_name


def _query_key(record: dict[str, object]) -> str:
    # Keep temporal variants distinct in benchmark checkpoint/resume logic.
    query = str(record.get("query", "")).strip()
    query_timestamp = str(record.get("query_timestamp", "") or "").strip()
    ground_truth_answer = str(record.get("ground_truth_answer", "") or "").strip()
    return "\u241f".join((query, query_timestamp, ground_truth_answer))


def _legacy_query_key_without_timestamp(record: dict[str, object]) -> str:
    # Older progress lines may not include query_timestamp (e.g., MHQA records).
    query = str(record.get("query", "")).strip()
    ground_truth_answer = str(record.get("ground_truth_answer", "") or "").strip()
    return "\u241f".join((query, "", ground_truth_answer))


def _model_tag(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (model or "default").lower()).strip("-")


def _cell_key(record: dict[str, object]) -> str:
    return "\u241f".join((_query_key(record), f"k{record.get('top_k')}", str(record.get("generator_model"))))


def _benchmark_sample(queries: list, test_size_pct: float, seed: int = 42) -> list:
    ordered = sorted(queries, key=lambda q: (q.query, q.query_timestamp or ""))
    if not ordered:
        return []
    if not (0.1 <= test_size_pct <= 100.0):
        raise SystemExit("--test-size-pct must be within [0.1, 100.0].")

    total = len(ordered)
    if test_size_pct >= 100.0:
        return ordered

    sample_size = max(1, int(total * (test_size_pct / 100.0)))
    rng = random.Random(seed)
    return rng.sample(ordered, sample_size)


def _build_components(cfg: InferenceConfig):
    if not cfg.groq_api_key:
        raise SystemExit("Missing Groq API key. Provide --groq-api-key or set GROQ_API_KEY.")

    extractor = QueryEntityExtractor(groq_api_key=cfg.groq_api_key, llm_model=cfg.llm_model, llm_seed=cfg.llm_seed)
    generator = AnswerGenerator(
        groq_api_key=cfg.groq_api_key,
        llm_model=cfg.llm_model,
        llm_seed=cfg.llm_seed,
        global_insufficient_max_attempts=1,
    )

    local_retriever = None
    if cfg.retriever_mode == "local":
        missing = [
            name
            for name, value in [
                ("--postgres-db", cfg.postgres_db),
                ("--postgres-user", cfg.postgres_user),
                ("--postgres-password", cfg.postgres_password),
                ("--graph-name", cfg.graph_name),
            ]
            if not value
        ]
        if missing:
            raise SystemExit(f"Missing required args for retriever mode {cfg.retriever_mode}: {', '.join(missing)}")

        if cfg.retriever_mode == "local":
            ablation = bool(cfg.ablation_mode)
            local_retriever = LocalRetriever(
                connection_string=cfg.connection_string,
                graph_name=cfg.graph_name,
                collection_name=cfg.collection_name,
                embedding_model=cfg.embedding_model,
                model_cache_dir=cfg.model_cache_dir,
                top_k=cfg.local_top_k,
                groq_api_key=cfg.groq_api_key,
                llm_model=cfg.llm_model,
                llm_seed=cfg.llm_seed,
                debug=cfg.debug,
                mu_sem=cfg.retrieval_mu_sem,
                mu_time=cfg.retrieval_mu_time,
                time_decay_sigma_days=cfg.retrieval_time_decay_sigma_days,
                abl_no_boundary_selection=ablation and cfg.abl_no_boundary_selection,
                abl_no_anchor_judge=ablation and cfg.abl_no_anchor_judge,
            )

    return extractor, generator, local_retriever


def _run_single_query(
        *,
        query: str,
        query_timestamp: str | None,
        cfg: InferenceConfig,
        extractor: QueryEntityExtractor,
        generator: AnswerGenerator,
        local_retriever,
):
    return process_query(
        pipeline_input=QueryPipelineInput(
            original_user_query=query,
            dataset_name=_dataset_name(cfg.collection_name),
            query_timestamp=query_timestamp,
            retriever_mode=cfg.retriever_mode,
        ),
        extractor=extractor,
        local_retriever=local_retriever,
        answer_generator=generator,
    )


def _output_dir(cfg: InferenceConfig) -> Path:
    """Resolve the output directory under data/output/.

    Uses --output-subdir when provided (e.g. an ablation label), otherwise the
    collection name. This keeps ablation runs isolated from the main results.
    """
    subdir = cfg.output_subdir.strip() if isinstance(cfg.output_subdir, str) else ""
    leaf = subdir if subdir else cfg.collection_name
    return _PROJECT_ROOT / "data" / "output" / leaf


def _run_label(cfg: InferenceConfig) -> str:
    """Filename label for this run, taken from the --output-subdir leaf.

    This makes ablation result files self-describing, e.g.
    run_logs_no_boundary_<ts>.json. Empty for normal runs, so production
    filenames stay run_logs_<ts>.json.
    """
    subdir = cfg.output_subdir.strip() if isinstance(cfg.output_subdir, str) else ""
    if not subdir:
        return ""
    leaf = subdir.rstrip("/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", leaf).strip("_")


def _write_run_log(out_dir: Path, records: list[dict[str, object]], label: str = "") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"run_logs_{label}_{ts}" if label else f"run_logs_{ts}"
    out_path = out_dir / f"{stem}.json"
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def _run_interactive(cfg: InferenceConfig, extractor, generator, local_retriever) -> None:
    print("Interactive mode. Type 'exit' or 'quit' to stop.")
    initial_query = cfg.query.strip() if isinstance(cfg.query, str) else ""
    pending = [initial_query] if initial_query else []

    while True:
        if pending:
            query = pending.pop(0)
        else:
            query = input("query> ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break

        artifacts = _run_single_query(
            query=query,
            query_timestamp=None,
            cfg=cfg,
            extractor=extractor,
            generator=generator,
            local_retriever=local_retriever,
        )
        print("\nAnswer:")
        print(artifacts.generated_answer or "Unsure")
        if artifacts.retrieved_evidence:
            print("\nRetrieved context:")
            for idx, item in enumerate(artifacts.retrieved_evidence, start=1):
                print(f"{idx}. {item}")
        print("")


def _run_random(cfg: InferenceConfig, extractor, generator, local_retriever) -> None:
    if not all([cfg.postgres_db, cfg.postgres_user, cfg.postgres_password]):
        raise SystemExit("Random mode requires PostgreSQL connection args.")

    feeder = QueryFeeder(connection_string=cfg.connection_string, collection_name=cfg.collection_name)
    requested = max(1, cfg.limit)
    queries = feeder.get_queries(limit=None, random_order=True)
    output: list[dict[str, object]] = []
    dataset_name = _dataset_name(cfg.collection_name)
    oom_skipped = 0
    preferred_device = "cuda" if torch.cuda.is_available() else "cpu"

    # Setup animation if enabled and limit is 1
    animator_orchestrator = None
    if cfg.enable_animation and requested == 1 and cfg.retriever_mode == "local":
        try:
            from documentation.visualization.orchestrator import RetrieverVisualizationOrchestrator
            from documentation.visualization.retriever_with_snapshots import LocalRetrieverWithSnapshots
            
            animator_orchestrator = RetrieverVisualizationOrchestrator(
                graph_name=cfg.graph_name,
                connection_string=cfg.connection_string,
                output_dir=Path(cfg.animation_output_dir) if cfg.animation_output_dir else None,
            )
            
            # Wrap the retriever with snapshot capture
            snapshot_capture = animator_orchestrator.get_snapshot_capture()
            local_retriever = LocalRetrieverWithSnapshots(
                connection_string=cfg.connection_string,
                graph_name=cfg.graph_name,
                collection_name=cfg.collection_name,
                embedding_model=cfg.embedding_model,
                model_cache_dir=cfg.model_cache_dir,
                top_k=cfg.local_top_k,
                groq_api_key=cfg.groq_api_key,
                llm_model=cfg.llm_model,
                llm_seed=cfg.llm_seed,
                debug=cfg.debug,
                snapshot_capture=snapshot_capture,
            )
            print("[ANIMATION] Animation capture enabled for single query retrieval")
        except Exception as e:
            print(f"[ANIMATION] Failed to setup animation: {e}")
            animator_orchestrator = None

    retrievers = [retriever for retriever in (local_retriever,) if retriever is not None]
    for retriever in retrievers:
        retriever.set_embedding_runtime_policy(preferred_device=preferred_device, allow_cpu_fallback_on_oom=False)

    query_index = 0
    try:
        for row in queries:
            if len(output) >= requested:
                break

            query_index += 1
            try:
                artifacts = _run_single_query(
                    query=row.query,
                    query_timestamp=row.query_timestamp,
                    cfg=cfg,
                    extractor=extractor,
                    generator=generator,
                    local_retriever=local_retriever,
                )
            except torch.OutOfMemoryError:
                oom_skipped += 1
                if cfg.debug:
                    tqdm.write("[INF-DEBUG][RANDOM] Skipping query due to GPU OOM (CPU fallback disabled).")
                continue

            record = format_output_record(row, artifacts, dataset_name)
            output.append(record)
            print(f"Q: {row.query}")
            print(f"A*: {row.answer}")
            print(f"A: {record['predicted_answer']}")
            print("-")
            
            # Generate animation if orchestrator is available
            if animator_orchestrator and query_index == 1:
                try:
                    query_id = f"query_{query_index:03d}"
                    animation_path = animator_orchestrator.generate_animation(
                        query_id=query_id,
                        image_format=cfg.animation_format,
                        render_mode=cfg.animation_render_mode,
                    )
                    if animation_path:
                        print(f"[ANIMATION] Generated animation: {animation_path}")
                except Exception as e:
                    print(f"[ANIMATION] Failed to generate animation: {e}")
    finally:
        for retriever in retrievers:
            retriever.reset_embedding_runtime_policy()

    if oom_skipped:
        print(f"Skipped {oom_skipped} random queries due to GPU OOM.")
    if len(output) < requested:
        print(f"Only produced {len(output)} records out of requested {requested}.")

    out_path = _write_run_log(_output_dir(cfg), output, _run_label(cfg))
    print(f"Saved {len(output)} records to {out_path}")


def _run_benchmark(cfg: InferenceConfig, extractor, generator, local_retriever) -> None:
    if not all([cfg.postgres_db, cfg.postgres_user, cfg.postgres_password]):
        raise SystemExit("Benchmark mode requires PostgreSQL connection args.")

    feeder = QueryFeeder(connection_string=cfg.connection_string, collection_name=cfg.collection_name)
    deduplicate_for_sampling = True
    if cfg.debug and "debug" in cfg.collection_name.lower():
        deduplicate_for_sampling = False

    all_queries = feeder.get_queries(limit=None, random_order=False, deduplicate=deduplicate_for_sampling)
    sampled = _benchmark_sample(all_queries, test_size_pct=cfg.test_size_pct, seed=42)
    dataset_name = _dataset_name(cfg.collection_name)

    slice_ks = sorted({int(x) for x in str(cfg.slice_ks).split(",") if str(x).strip()}, reverse=True)
    gen_models = [m.strip() for m in str(cfg.gen_models).split(",") if m.strip()]
    generators = {
        gm: AnswerGenerator(groq_api_key=cfg.groq_api_key, llm_model=gm,
                            llm_seed=cfg.llm_seed, global_insufficient_max_attempts=1)
        for gm in gen_models
    }

    def _emit_row(row, out_f) -> int:
        base = _query_key({"query": row.query, "query_timestamp": row.query_timestamp or "",
                           "ground_truth_answer": row.answer})
        pending = [(k, gm) for k in slice_ks for gm in gen_models
                   if "\u241f".join((base, f"k{k}", gm)) not in completed]
        if not pending:
            return 0
        pin = QueryPipelineInput(
            original_user_query=row.query, dataset_name=dataset_name,
            query_timestamp=row.query_timestamp, retriever_mode=cfg.retriever_mode)
        _t0 = time.perf_counter()
        extraction, finalized_query, retrieved = retrieve_for_query(pin, extractor, local_retriever)
        retrieval_time_s = round(time.perf_counter() - _t0, 4)
        count = len(retrieved)
        gen_cache: dict = {}
        written_cells = 0
        for k in slice_ks:
            for gm in gen_models:
                if (k, gm) not in pending:
                    continue
                eff = min(k, count)
                sliced = retrieved[:eff]
                ck = (eff, gm)
                if ck in gen_cache:
                    answer, gen_t = gen_cache[ck]
                else:
                    _g0 = time.perf_counter()
                    answer = generate_answer_for(pin, generators[gm], sliced)
                    gen_t = round(time.perf_counter() - _g0, 4)
                    gen_cache[ck] = (answer, gen_t)
                artifacts = QueryPipelineArtifacts(
                    extraction=extraction, finalized_query=finalized_query,
                    retrieved_evidence=sliced, generated_answer=answer)
                record = format_output_record(
                    row, artifacts, dataset_name, top_k=k, generator_model=gm,
                    retrieval_time_s=retrieval_time_s, generation_time_s=gen_t)
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()
                completed.add(_cell_key(record))
                written_cells += 1
        return written_cells

    out_dir = _output_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "benchmark_progress.jsonl"

    completed: set[str] = set()
    if progress_path.exists():
        with progress_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                    completed.add(_cell_key(parsed))
                except json.JSONDecodeError:
                    continue

    skipped_as_completed = 0
    written = 0
    deferred_for_cpu: list = []

    retrievers = [retriever for retriever in (local_retriever,) if retriever is not None]

    for retriever in retrievers:
        retriever.set_embedding_runtime_policy(preferred_device="cuda", allow_cpu_fallback_on_oom=False)

    try:
        with progress_path.open("a", encoding="utf-8") as f:
            for row in tqdm(sampled, desc="benchmark(gpu)", unit="query"):
                try:
                    written += _emit_row(row, f)
                except torch.OutOfMemoryError:
                    deferred_for_cpu.append(row)
                    continue

            if deferred_for_cpu:
                tqdm.write(f"Skipped {len(deferred_for_cpu)} queries due to GPU OOM.")
                run_cpu_pass = False
                try:
                    reply = input("Run skipped GPU-OOM queries on CPU now? [y/N]: ").strip().lower()
                    run_cpu_pass = reply in {"y", "yes"}
                except EOFError:
                    tqdm.write("No interactive input available; CPU pass skipped.")

                if run_cpu_pass:
                    for retriever in retrievers:
                        retriever.set_embedding_runtime_policy(preferred_device="cpu", allow_cpu_fallback_on_oom=True)

                    for row in tqdm(deferred_for_cpu, desc="benchmark(cpu)", unit="query"):
                        written += _emit_row(row, f)
    finally:
        for retriever in retrievers:
            retriever.reset_embedding_runtime_policy()

    with progress_path.open("r", encoding="utf-8") as f:
        consolidated = [json.loads(line) for line in f if line.strip()]

    groups: dict[tuple, list] = {}
    for rec in consolidated:
        groups.setdefault((rec.get("top_k"), rec.get("generator_model")), []).append(rec)
    label = _run_label(cfg)
    for (k, gm), recs in groups.items():
        cell_label = f"{label}_k{k}_{_model_tag(gm)}" if label else f"k{k}_{_model_tag(gm)}"
        _write_run_log(out_dir, recs, cell_label)
    progress_path.unlink(missing_ok=True)


def main() -> None:
    cfg = get_inference_config()
    extractor, generator, local_retriever = _build_components(cfg)

    if cfg.mode == "interactive":
        _run_interactive(cfg, extractor, generator, local_retriever)
        return
    if cfg.mode == "random":
        _run_random(cfg, extractor, generator, local_retriever)
        return
    if cfg.mode == "benchmark":
        _run_benchmark(cfg, extractor, generator, local_retriever)
        return
    raise SystemExit(f"Unsupported mode: {cfg.mode}")


if __name__ == "__main__":
    main()
