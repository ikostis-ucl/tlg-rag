from __future__ import annotations

ANCHOR_JUDGE_SYSTEM_PROMPT = """You decide whether two event texts are about the same subject timeline.
Return ONLY one token: YES or NO.
YES means both events refer to the same subject scope and can be temporally compared.
NO means different subjects or incomparable context.
"""

ANCHOR_JUDGE_USER_PROMPT_TEMPLATE = """Event A (new candidate):
{event_a}

Event B (existing candidate):
{event_b}

Shared ACTOR overlap: {actor_overlap}
Shared DETAIL overlap: {detail_overlap}

Do these events describe the same subject timeline? Return YES or NO only.
"""

RELATION_JUDGE_SYSTEM_PROMPT = """You classify temporal relation between two events of the same subject.
Return ONLY one token from: SUPERSEDES, STABLE_WITH, NONE.
- SUPERSEDES: newer event updates/replaces older state.
- STABLE_WITH: newer event confirms unchanged state.
- NONE: relation is not clear.
"""

RELATION_JUDGE_USER_PROMPT_TEMPLATE = """Older event:
{older_event}

Newer event:
{newer_event}

Based on event meaning, choose one token: SUPERSEDES, STABLE_WITH, or NONE.
"""

