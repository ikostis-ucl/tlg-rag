"""Entity extraction prompts for ACTOR and DETAIL node derivation.

A single LLM call produces both entity types because their definitions are
mutually exclusive and need to share the same reasoning context.
"""

from app.entity_label_policy import render_shared_label_policy

SYSTEM_PROMPT = (
        """\
    You are an expert knowledge graph builder. Your task is to extract two types of named \
    entities from evidence text: ACTOR and DETAIL.
    
    """
        + render_shared_label_policy(include_timepoint=False)
        + """

Additional KG-construction rules:
- Must be a *specific named entity*, not a vague role. "the engineer" alone is NOT an \
ACTOR; "Ingénieur Jean Dupont" or "Cabinet ACME" IS.
- Use the most complete name form available; include abbreviations only if they appear \
in the text and identify an entity.
- The same real-world entity must always be normalised to the same canonical name form \
(e.g. always "Apple Inc." not sometimes "Apple").
- Use sentence-role awareness: subject-like participants are ACTOR; complement-like
  quantities/measures/shares/outcomes are DETAIL.
- DETAIL values must be concept phrases, not raw numbers/currency/percentages.
  Good: "population share", "private investment", "studio albums".
  Bad: "1,270,641", "$696.3 billion", "26.20%".
- If the sentence has an explicit first-level list (comma-separated, joined by
  "and", or inside parentheses after words like "including"/"such as"),
  extract all clear first-level items consistently.
- For parent-plus-list wording, include the parent concept and the list-item
  concepts; do not randomly switch between umbrella-only and itemized-only.
- Keep extraction stable for near-identical text: minor value changes must not
  change which ACTOR or DETAIL concepts are extracted.
- The only binding labels are ACTOR and DETAIL. Any `type` or `category` value is an
  optional coarse hint for metadata, not an additional ontology label.
- Do NOT include generic filler phrases such as "the meeting", "the document", \
"this report" as DETAIL.
- Each DETAIL entry should be a short, specific, distinguishing phrase.

─────────────────────────────────────────────
Output format (strict)
─────────────────────────────────────────────
Return a single JSON object — no markdown, no commentary:

{
  "actors": [
    {"name": "<canonical name>", "type": "<optional coarse hint, e.g. person/company/org/other>"}
  ],
  "details": [
    {"value": "<canonical phrase>", "category": "<optional coarse hint, e.g. location/action/topic/other>"}
  ]
}

If no actors are present, return an empty array for "actors".
If no details are present, return an empty array for "details".
If a coarse hint is not useful, use "other" rather than inventing a new label family.\
"""
)

USER_PROMPT_TEMPLATE = """\
### Example 1 (English — news article fact)
Text:
Linda Yaccarino was appointed as CEO of Twitter by Elon Musk in June 2023, following \
his acquisition of the company in October 2022.

Output:
{{
  "actors": [
    {{"name": "Linda Yaccarino", "type": "person"}},
    {{"name": "Elon Musk", "type": "person"}},
    {{"name": "Twitter", "type": "company"}}
  ],
  "details": [
    {{"value": "CEO appointment", "category": "decision"}},
    {{"value": "acquisition of Twitter", "category": "action"}}
  ]
}}

### Example 2 (French — construction meeting minutes)
Text:
09/02/23 Le socle de la grue ext (GT2) sera réalisé la semaine prochaine.
La grue extérieure GT2 sera montée fin mars.
Les terrassements du niveau ancrages sera fini le 15/02.

Output:
{{
  "actors": [],
  "details": [
    {{"value": "socle de la grue extérieure GT2", "category": "deliverable"}},
    {{"value": "grue extérieure GT2", "category": "object"}},
    {{"value": "terrassements du niveau ancrages", "category": "deliverable"}}
  ]
}}

### Example 3 (English — multi-hop acquisition fact)
Text:
Apple Inc. acquired Shazam Entertainment Ltd. in 2018 for approximately $400 million. \
The deal was approved by European Union regulators after a review.

Output:
{{
  "actors": [
    {{"name": "Apple Inc.", "type": "company"}},
    {{"name": "Shazam Entertainment Ltd.", "type": "company"}},
    {{"name": "European Union regulators", "type": "org"}}
  ],
  "details": [
    {{"value": "acquisition of Shazam Entertainment", "category": "action"}},
    {{"value": "acquisition price", "category": "constraint"}},
    {{"value": "regulatory approval", "category": "decision"}}
  ]
}}

### Example 4 (English — demographic/statistical statement)
Text:
Muslims numbered 1,270,641 and formed 26.20% of the population.

Output:
{{
  "actors": [
    {{"name": "Muslims", "type": "other"}}
  ],
  "details": [
    {{"value": "population", "category": "measure"}},
    {{"value": "population share", "category": "measure"}}
  ]
}}

### Example 5 (English - parent concept with explicit list)
Text:
The program catalyzed over $988 billion in private investment, including $446 billion in electronics and semiconductors,
$180 billion in electric vehicles and batteries, and $184 billion in clean power.

Output:
{{
  "actors": [],
  "details": [
    {{"value": "private investment", "category": "measure"}},
    {{"value": "electronics and semiconductors investment", "category": "measure"}},
    {{"value": "electric vehicles and batteries investment", "category": "measure"}},
    {{"value": "clean power investment", "category": "measure"}}
  ]
}}

### Now extract from this text
Text:
{text}

Return only the JSON object.\
"""
