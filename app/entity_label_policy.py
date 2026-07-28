"""Shared ontology wording for ACTOR / DETAIL / TIMEPOINT prompt policies.

This module centralizes the primary-label semantics that must stay aligned
between query-time entity extraction and KG-generation entity extraction.

Only the top-level labels ACTOR / DETAIL / TIMEPOINT are architecturally
binding. Any finer-grained type/category words mentioned here are prompt-side
guidance only.
"""

from __future__ import annotations

ACTOR_POLICY_BLOCK = """\
ACTOR — the WHO of the event
Physical or legal entities that participate in, perform, decide, approve, own,
govern, are appointed, or are otherwise directly referenced as identifiable
parties in the event.

Helpful coarse descriptors may include person, company, organization, authority,
team, contractor, or other. These descriptors are advisory only and do not form
additional ontology labels.

Rules for ACTOR:
- Must be a specific named entity, not a vague role.
- Use ACTOR only when the mention refers to an entity treated as an actor,
  institution, organization, authority, team, contractor, company, or person.
- Prefer ACTOR when a mention functions as the subject-like participant of the
  event statement (the entity that has/does/is reported), even when the
  predicate is statistical (e.g., "X numbered ...", "X accounted for ...").
- Administrative or geographic units are ACTOR only when the text treats them as
  an acting institution or governing body, not merely as a place or area.
- For coordinated named participants (comma-separated and/or joined by "and"),
  extract each clear participant as a separate ACTOR mention.
- Keep actor extraction stable for near-identical wording; small numeric changes
  in the same sentence must not change which ACTOR mentions are extracted.
"""

DETAIL_POLICY_BLOCK = """\
DETAIL — the WHAT / WHERE / QUALIFIER of the event
Everything materially significant that is NOT an ACTOR and NOT a temporal
expression. This includes actions, outcomes, locations, constraints, measures,
quantities, targets, objects, topics, and other contextual qualifiers.

Helpful coarse descriptors may include action, decision, location,
deliverable, object, topic, constraint, or other. These descriptors are
advisory only and do not form additional ontology labels.

Rules for DETAIL:
- Do NOT include bare dates or timestamps.
- Use DETAIL for locations, scopes, areas, and geographic references when they
  are used as places rather than acting institutions.
- Prefer DETAIL for complement-like information attached to an ACTOR statement:
  quantities, shares, measurements, outcomes, objects, and qualifiers
  (e.g., "26.2% of the population", "1,270,641", "in 2024 census results").
- DETAIL should be expressed as a concept phrase, not a raw numeric literal.
  Prefer "population share" over "26.2%" and "private investment" over "$696.3 billion".
- If a sentence states a parent concept and an explicit first-level list
  (especially after "including", "such as", or in parentheses), extract the
  parent concept and each listed concept as separate DETAIL mentions.
- Keep DETAIL extraction stable for near-identical wording: if the structure is
  unchanged, extract the same concept set even when values differ.
- Population-like or quantity-like nouns such as households, residents,
  population, dwellings, headcount, counts, totals, and measures belong to
  DETAIL, not ACTOR.
- Administrative or geographic units such as parish, district, borough,
  municipality, county, region, village, neighbourhood, and area usually belong
  to DETAIL when they specify the place, scope, or subject area of the event.
"""

TIMEPOINT_POLICY_BLOCK = """\
TIMEPOINT — the WHEN of the event
Explicit or implicit temporal anchors such as a date, datetime, month, year, or
period marker. Extract only the temporal value itself; do not include direction
words such as before, after, until, or since inside the TIMEPOINT value.

Rules for TIMEPOINT:
- TIMEPOINT expressions must not also be emitted as ACTOR or DETAIL.
- If a temporal direction exists, capture that separately in task-specific
  output fields rather than changing the TIMEPOINT string.
"""

SHARED_DISAMBIGUATION_BLOCK = """\
Shared boundary rules:
- ACTOR and DETAIL are mutually exclusive labels.
- Only the primary labels ACTOR, DETAIL, and TIMEPOINT are part of the shared
  ontology at this stage.
- If a mention is primarily a place, area, jurisdiction, or scope, prefer
  DETAIL (usually location).
- If a mention is primarily an acting institution, organization, authority, or
  legal body, prefer ACTOR.
- Use grammatical role as a tie-breaker: subject-like participant mentions
  should be ACTOR; predicate/complement-like content should be DETAIL.
- Keep labels invariant under active/passive phrasing when semantic roles are
  unchanged.
- Handle parenthetical aliases consistently: prefer the most identifiable
  canonical mention from the text and avoid switching forms across similar
  sentences.
- Any optional type/category wording is descriptive guidance for the LLM, not a
  schema-level label set.
- Preserve the wording needed to keep the mention identifiable.
- Do not invent entities that are not supported by the text.
"""


def render_shared_label_policy(*, include_timepoint: bool) -> str:
    """Return the canonical ontology text for prompt assembly."""
    blocks = [ACTOR_POLICY_BLOCK, DETAIL_POLICY_BLOCK]
    if include_timepoint:
        blocks.append(TIMEPOINT_POLICY_BLOCK)
    blocks.append(SHARED_DISAMBIGUATION_BLOCK)
    return "\n\n".join(blocks)
