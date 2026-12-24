"""Entity extractor: single Groq LLM call returning ACTOR and DETAIL graph nodes."""
from __future__ import annotations

import json
import re
import uuid

from groq import Groq

from .concept_extractor import extract_concept, is_numeric_only
from .models import ACTOR_LABEL, DETAIL_LABEL, GraphNode
from .normalization import normalize_entity_key
from .prompts.entity_extraction import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


def _make_actor_id(normalized_key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"actor::{normalized_key}"))


def _make_detail_id(normalized_key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"detail::{normalized_key}"))


def _build_actor_node(name: str, actor_type: str, context_text: str) -> GraphNode:
    normalized = normalize_entity_key(name, actor_type)
    node_id = _make_actor_id(normalized)
    return GraphNode(
        label=ACTOR_LABEL,
        node_id=node_id,
        properties={
            "id": node_id,
            "name": name,
            "type": actor_type,
            "normalized_key": normalized,
            "context_text": context_text,
        },
    )


def _build_detail_node(value: str, category: str, context_text: str) -> GraphNode:
    # Extract stable concept from value (strips numeric/monetary suffixes)
    concept = extract_concept(value, category)
    normalized = normalize_entity_key(concept, category)
    node_id = _make_detail_id(normalized)
    return GraphNode(
        label=DETAIL_LABEL,
        node_id=node_id,
        properties={
            "id": node_id,
            "value": concept,  # Store concept, not value+number
            "category": category,
            "normalized_key": normalized,
            "context_text": context_text,
        },
    )


def _looks_actor_like(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return False
    if is_numeric_only(cleaned):
        return False
    if not re.search(r"[A-Za-z]", cleaned):
        return False
    if cleaned.lower().startswith(("of ", "in ", "at ", "for ", "to ", "from ", "the ")):
        return False
    # Proper names/organizations often preserve uppercase in source wording.
    return bool(re.search(r"[A-Z]", cleaned))


def _is_actor_promotable_detail_category(category: str) -> bool:
    normalized = category.strip().lower()
    if not normalized:
        return True
    return normalized in {
        "other",
        "entity",
        "actor",
        "person",
        "organization",
        "organisation",
        "org",
        "company",
        "institution",
        "team",
    }


def _parse_response(raw: str, context_text: str) -> tuple[list[GraphNode], list[GraphNode]]:
    """Parse the LLM JSON response into actor and detail node lists."""
    raw = re.sub(r"^```[a-z]*\n?", "", raw.strip())
    raw = re.sub(r"\n?```$", "", raw)

    data = json.loads(raw)

    seen_actors: set[str] = set()
    actor_nodes: list[GraphNode] = []
    actor_names: list[str] = []
    for item in data.get("actors") or []:
        name = str(item.get("name", "")).strip()
        actor_type = str(item.get("type", "other")).strip()
        if not name:
            continue
        key = normalize_entity_key(name, actor_type)
        if key in seen_actors:
            continue
        seen_actors.add(key)
        actor_names.append(name)
        actor_nodes.append(_build_actor_node(name, actor_type, context_text))

    seen_details: set[str] = set()
    detail_nodes: list[GraphNode] = []
    raw_detail_items: list[tuple[str, str]] = []
    for item in data.get("details") or []:
        value = str(item.get("value", "")).strip()
        category = str(item.get("category", "other")).strip()
        if not value:
            continue
        concept = extract_concept(value, category)
        if not concept or is_numeric_only(concept):
            # Keep only stable concept-like detail nodes.
            continue
        key = normalize_entity_key(concept, category)
        if key in seen_details:
            continue
        seen_details.add(key)
        raw_detail_items.append((concept, category))
        detail_nodes.append(_build_detail_node(concept, category, context_text))

    # Conservative drift repair: if ACTOR is empty, promote one actor-like detail phrase.
    if not actor_nodes:
        promoted_index = None
        for idx, (concept, category) in enumerate(raw_detail_items):
            if not _is_actor_promotable_detail_category(category):
                continue
            if _looks_actor_like(concept):
                actor_key = normalize_entity_key(concept, "other")
                if actor_key not in seen_actors:
                    actor_nodes.append(_build_actor_node(concept, "other", context_text))
                    seen_actors.add(actor_key)
                    promoted_index = idx
                    break
        if promoted_index is not None:
            detail_nodes = [node for i, node in enumerate(detail_nodes) if i != promoted_index]

    return actor_nodes, detail_nodes


def extract_entities(
        text: str,
        groq_api_key: str,
        llm_model: str,
        llm_seed: int = 42,
        evidence_id: str = "",
        debug: bool = False,
) -> tuple[list[GraphNode], list[GraphNode]]:
    """Return (actor_nodes, detail_nodes) extracted from evidence text via a single LLM call.

    Falls back to ([], []) on any API or parse failure.
    """
    try:
        client = Groq(api_key=groq_api_key)
        response = client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text)},
            ],
            temperature=0.0,
            seed=llm_seed,
        )
        raw = response.choices[0].message.content
        actor_nodes, detail_nodes = _parse_response(raw, text)
        return actor_nodes, detail_nodes
    except Exception:  # noqa: BLE001 — fallback: skip entity extraction for this record
        return [], []
