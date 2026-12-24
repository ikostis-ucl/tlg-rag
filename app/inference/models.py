from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class QueryEntityExtractionResult:
    """LLM-extracted query entities aligned with GRAPH_SCHEMA labels."""

    original_user_query: str
    finalized_query: str
    timepoints: list[dict] = field(default_factory=list)
    actors: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    timepoint_bound: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_user_query": self.original_user_query,
            "finalized_query": self.finalized_query,
            "TIMEPOINT": self.timepoints,
            "ACTOR": self.actors,
            "DETAIL": self.details,
            "TIMEPOINT_BOUND": self.timepoint_bound,
        }


@dataclass(frozen=True)
class QueryPipelineInput:
    """Input contract for the inference pipeline scaffold."""

    original_user_query: str
    dataset_name: str
    query_timestamp: str | None = None
    system_prompt: str | None = None
    user_prompt_template: str | None = None
    user_prompt_variables: Mapping[str, Any] = field(default_factory=dict)
    retriever_mode: str = "local"


@dataclass(frozen=True)
class QueryPipelineArtifacts:
    """Pipeline output object aligned with retrieval/generation/output formatting stages."""

    extraction: QueryEntityExtractionResult
    finalized_query: str
    retrieved_evidence: list[str] = field(default_factory=list)
    generated_answer: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_entity_extraction": self.extraction.to_dict(),
            "temporal_bound": self.extraction.timepoint_bound,
            "finalized_query": self.finalized_query,
            "retrieved_evidence": self.retrieved_evidence,
            "generated_answer": self.generated_answer,
        }
