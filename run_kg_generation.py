from __future__ import annotations

import argparse

from app.kg_generation import build_kg_generation_pipeline
from config import get_kg_generation_config


def _resolve_graph_init_action(graph_exists: bool) -> str | None:
    if not graph_exists:
        return "update"

    prompt = (
        "Graph already exists. Choose action: "
        "(u)pdate existing graph, (d)rop and rebuild, or (c)ancel: "
    )
    while True:
        choice = input(prompt).strip().lower()
        if choice == "u":
            return "update"
        if choice == "d":
            return "drop"
        if choice == "c":
            return None
        print("Invalid choice. Please enter 'u', 'd', or 'c'.")


def _parse_headless_action() -> str | None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--headless-action",
        choices=["update", "drop", "cancel"],
        default=None,
        help="Run non-interactively by forcing graph init action",
    )
    args, _ = parser.parse_known_args()
    return args.headless_action


def main() -> None:
    headless_action = _parse_headless_action()
    cfg = get_kg_generation_config()

    # Ablation flags are honored only when ablation_mode is set, so a normal run
    # (ablation_mode=False) is byte-for-byte identical to the production pipeline.
    ablation = bool(cfg.ablation_mode)

    pipeline = build_kg_generation_pipeline(
        connection_string=cfg.connection_string,
        collection_name=cfg.collection_name,
        graph_name=cfg.graph_name,
        dataset_type=cfg.dataset_type,
        groq_api_key=cfg.groq_api_key,
        llm_model=cfg.llm_model,
        llm_seed=cfg.llm_seed,
        event_splitting_model=cfg.event_splitting_model,
        embedding_model=cfg.embedding_model,
        model_cache_dir=cfg.model_cache_dir,
        dedup_llm_model=cfg.dedup_llm_model,
        event_linking_strategy=cfg.event_linking_strategy,
        event_link_relation_judge_band_low=cfg.event_link_relation_judge_band_low,
        event_link_stable_restatement_similarity=cfg.event_link_stable_restatement_similarity,
        event_link_max_predecessors=cfg.event_link_max_predecessors,
        event_link_thread_attach_threshold=cfg.event_link_thread_attach_threshold,
        event_link_llm_model=cfg.event_link_llm_model,
        abl_no_thread_isolation=ablation and cfg.abl_no_thread_isolation,
        abl_uniform_relations=ablation and cfg.abl_uniform_relations,
        abl_no_relation_judge=ablation and cfg.abl_no_relation_judge,
        abl_no_dedup_judge=ablation and cfg.abl_no_dedup_judge,
        debug=cfg.debug,
    )

    if headless_action is not None:
        action = None if headless_action == "cancel" else headless_action
    else:
        action = _resolve_graph_init_action(graph_exists=pipeline.graph_exists())

    if action is None:
        print("KG generation canceled by user.")
        return

    pipeline.initialize_graph(action=action)

    stats = pipeline.run(batch_size=cfg.batch_size, limit=cfg.limit)

    print("KG generation completed.")
    print(f"- processed_evidence: {stats.processed_evidence}")
    print(f"- created_nodes: {stats.created_nodes}")
    print(f"- created_edges: {stats.created_edges}")
    print(f"- finished_at_utc: {stats.finished_at_utc}")


if __name__ == "__main__":
    main()
