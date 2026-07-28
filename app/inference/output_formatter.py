from __future__ import annotations

from datetime import datetime, timezone

from .models import QueryPipelineArtifacts
from .query_feeder import QueryRecord


def format_output_record(
        query_row: QueryRecord,
        artifacts: QueryPipelineArtifacts,
        dataset_name: str,
        *,
        top_k: int | None = None,
        generator_model: str | None = None,
        retrieval_time_s: float | None = None,
        generation_time_s: float | None = None,
) -> dict[str, object]:
    inference_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _extra = {
        "retrieved_count": len(artifacts.retrieved_evidence),
        "top_k": top_k,
        "generator_model": generator_model,
        "retrieval_time_s": retrieval_time_s,
        "generation_time_s": generation_time_s,
    }
    dataset = dataset_name.lower()
    if "mhqa" in dataset or "multihop" in dataset:
        return {
            "query": query_row.query,
            "query_timestamp": query_row.query_timestamp or "",
            "predicted_answer": artifacts.generated_answer or "Unsure",
            "ground_truth_answer": query_row.answer,
            "retrieved_evidence": list(artifacts.retrieved_evidence),
            "gold_relevant_evidence": list(query_row.gold_relevant_evidence),
            **_extra,
            "inference_timestamp": inference_timestamp,
        }
    record: dict[str, object] = {
        "query": query_row.query,
        "query_timestamp": query_row.query_timestamp or "",
        "temporal_bound": artifacts.extraction.timepoint_bound,
        "predicted_answer": artifacts.generated_answer or "Unsure",
        "ground_truth_answer": query_row.answer,
        "retrieved_evidence": list(artifacts.retrieved_evidence),
        "gold_relevant_evidence": list(query_row.gold_relevant_evidence),
        **_extra,
        "inference_timestamp": inference_timestamp,
    }
    return record
