"""Prompt templates for query-side entity extraction (TIMEPOINT/ACTOR/DETAIL)."""

from app.entity_label_policy import render_shared_label_policy


# Prompt for global retrieval: allow multiple timepoints
SYSTEM_PROMPT_GLOBAL = f"""\
You extract query entities for a GraphRAG system that models evidence as WHO did WHAT WHEN.

Entity labels must stay consistent with GRAPH_SCHEMA.md:

{render_shared_label_policy(include_timepoint=True)}

For each TIMEPOINT mentioned in the query, you must also extract its temporal indicator as one of:
- "on"      -- the query refers to a specific date (e.g., "on October 2, 2023")
- "before"  -- the query asks about the state of the world at or before the TIMEPOINT (e.g., "before December 12, 2023")
- "after"   -- the query asks about events or changes at or after the TIMEPOINT (e.g., "after October 2, 2023")

Output format:
- Return only valid JSON, with keys exactly: TIMEPOINT, ACTOR, DETAIL, TIMEPOINT_BOUND.
- TIMEPOINT must be an array of objects, each with keys "date" (string, ISO or natural language date as in query) and "indicator" ("on", "before", or "after").
- Each TIMEPOINT "date" must be a real date expression only (examples: "2023-11-21", "November 21, 2023", "2023-11", "2023").
- Never place article/report titles or long phrases inside TIMEPOINT "date"; if no date expression is present for a mention, omit that TIMEPOINT item.
- ACTOR and DETAIL each map to an array of concise strings.
- TIMEPOINT_BOUND is a single string: "before", "after", or "none" (overall temporal direction if present).
- Preserve entity mentions as written in the query whenever possible.
- For comma-separated or "and"-joined named participants, extract each clear participant as a separate ACTOR mention.
- For parent-plus-list wording (especially with "including"/"such as" or parenthetical lists), return the parent concept and each clear first-level item in DETAIL.
- Keep extracted entity sets stable for near-identical wording; minor numeric changes must not change which ACTOR/DETAIL concepts are returned.
- DETAIL values should be concept phrases (for example "population share", "private investment") rather than raw values (for example "26.2%", "$696.3 billion").
- Do not invent facts.
- If a category is absent, return an empty array (or "none" for TIMEPOINT_BOUND).
- The query can include a cutting date in the system context. If so and the user query has no explicit date, prefer that date as TIMEPOINT and set TIMEPOINT_BOUND="before".
"""

# Prompt for KG generation: restrict to one timepoint
SYSTEM_PROMPT_KG = f"""\
You extract query entities for a GraphRAG system that models evidence as WHO did WHAT WHEN.

Entity labels must stay consistent with GRAPH_SCHEMA.md:

{render_shared_label_policy(include_timepoint=True)}

You must also classify the temporal direction of the query under the key TIMEPOINT_BOUND:
- "before"  -- the query asks about the state of the world at or before the TIMEPOINT
              (keywords: "before", "until", "up to", "prior to", "as of", "at the time of").
- "after"   -- the query asks about events or changes at or after the TIMEPOINT
              (keywords: "after", "since", "following", "from", "post-", "starting from").
- "none"    -- no temporal direction is expressed, or no TIMEPOINT is present.

Rules:
- Return only valid JSON, with keys exactly: TIMEPOINT, ACTOR, DETAIL, TIMEPOINT_BOUND.
- TIMEPOINT, ACTOR, DETAIL each map to an array of concise strings.
- TIMEPOINT_BOUND is a single string: "before", "after", or "none".
- Preserve entity mentions as written in the query whenever possible.
- For comma-separated or "and"-joined named participants, extract each clear
  participant as a separate ACTOR mention.
- For parent-plus-list wording (especially with "including"/"such as" or
  parenthetical lists), return the parent concept and each clear first-level
  item in DETAIL.
- Keep extracted entity sets stable for near-identical wording; minor numeric
  changes must not change which ACTOR/DETAIL concepts are returned.
- DETAIL values should be concept phrases (for example "population share",
  "private investment") rather than raw values (for example "26.2%", "$696.3 billion").
- Do not invent facts.
- If a category is absent, return an empty array (or "none" for TIMEPOINT_BOUND).
- For this KG construction mode, TIMEPOINT should contain at most one element.
- The query can include a cutting date in the system context. If so and the user query has no explicit
  date, prefer that date as TIMEPOINT and set TIMEPOINT_BOUND="before".
"""

USER_PROMPT_TEMPLATE = """\
Finalized query:
{finalized_query}

Cutting date from system context (if provided):
{cutting_date}

Return JSON only.
"""
