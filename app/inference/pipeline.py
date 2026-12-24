from __future__ import annotations

from .answer_generator import AnswerGenerator
from .local_retriever import LocalRetriever
from .models import QueryPipelineArtifacts, QueryPipelineInput
from .query_entity_extractor import QueryEntityExtractor


def finalize_query(
        original_user_query: str,
        system_prompt: str | None,
        user_prompt_template: str | None,
        user_prompt_variables: dict[str, object],
) -> str:
    """Placeholder query finalization stage.

    Later this function can apply dataset prompt routing and query rewrites.
    For now it returns a deterministic formatted query string when a template is provided.
    """
    if not user_prompt_template:
        return original_user_query

    template_inputs = {"question": original_user_query, **user_prompt_variables}
    try:
        return user_prompt_template.format(**template_inputs)
    except KeyError:
        return original_user_query


def process_query(
        pipeline_input: QueryPipelineInput,
        extractor: QueryEntityExtractor,
        local_retriever: LocalRetriever | None = None,
        answer_generator: AnswerGenerator | None = None,
) -> QueryPipelineArtifacts:
    """Query pipeline: entity extraction → local retrieval → answer generation (§Boundary-Aware Retrieval)."""
    finalized_query = finalize_query(
        original_user_query=pipeline_input.original_user_query,
        system_prompt=pipeline_input.system_prompt,
        user_prompt_template=pipeline_input.user_prompt_template,
        user_prompt_variables=dict(pipeline_input.user_prompt_variables),
    )

    extraction = extractor.extract(
        finalized_query=finalized_query,
        original_user_query=pipeline_input.original_user_query,
        query_timestamp=pipeline_input.query_timestamp,
        retriever_mode=pipeline_input.retriever_mode,
    )

    if pipeline_input.retriever_mode == "local" and local_retriever is not None:
        retrieved_evidence = local_retriever.retrieve(
            extraction=extraction,
            finalized_query=finalized_query,
        )
    else:
        retrieved_evidence = []

    generated_answer = None
    if answer_generator is not None:
        generated_answer = answer_generator.generate(
            question=pipeline_input.original_user_query,
            retrieved_evidence=retrieved_evidence,
            dataset_name=pipeline_input.dataset_name,
            retriever_mode=pipeline_input.retriever_mode,
            query_timestamp=pipeline_input.query_timestamp,
        )

    return QueryPipelineArtifacts(
        extraction=extraction,
        finalized_query=finalized_query,
        retrieved_evidence=retrieved_evidence,
        generated_answer=generated_answer,
    )


def retrieve_for_query(
        pipeline_input: QueryPipelineInput,
        extractor: QueryEntityExtractor,
        local_retriever: LocalRetriever | None = None,
):
    """Stage-R: entity extraction + local retrieval (deterministic).

    Returns (extraction, finalized_query, retrieved_evidence) so Stage-G can be
    replayed over sliced evidence with different generator models."""
    finalized_query = finalize_query(
        original_user_query=pipeline_input.original_user_query,
        system_prompt=pipeline_input.system_prompt,
        user_prompt_template=pipeline_input.user_prompt_template,
        user_prompt_variables=dict(pipeline_input.user_prompt_variables),
    )
    extraction = extractor.extract(
        finalized_query=finalized_query,
        original_user_query=pipeline_input.original_user_query,
        query_timestamp=pipeline_input.query_timestamp,
        retriever_mode=pipeline_input.retriever_mode,
    )
    if pipeline_input.retriever_mode == "local" and local_retriever is not None:
        retrieved_evidence = local_retriever.retrieve(
            extraction=extraction,
            finalized_query=finalized_query,
        )
    else:
        retrieved_evidence = []
    return extraction, finalized_query, retrieved_evidence


def generate_answer_for(
        pipeline_input: QueryPipelineInput,
        answer_generator: AnswerGenerator,
        retrieved_evidence,
):
    """Stage-G: generate an answer over (already retrieved, possibly sliced) evidence."""
    return answer_generator.generate(
        question=pipeline_input.original_user_query,
        retrieved_evidence=retrieved_evidence,
        dataset_name=pipeline_input.dataset_name,
        retriever_mode=pipeline_input.retriever_mode,
        query_timestamp=pipeline_input.query_timestamp,
    )
