"""Event splitter: detect multiple temporal anchors in evidence text and split via LLM."""
from __future__ import annotations

import json
import re
import uuid

from groq import Groq

from .debug_utils import debug_write
from .models import EvidenceRecord
from .prompts.event_splitting import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

# ── Date detection patterns ──────────────────────────────────────────────────
_DATE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),  # DD/MM/YY(YY)
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # YYYY-MM-DD
    re.compile(r"\b\d{1,2}\.\d{2}\.\d{2,4}\b"),  # DD.MM.YY(YY)
    re.compile(
        r"\b\d{1,2}\s+"
        r"(?:janvier|février|mars|avril|mai|juin|juillet|ao[uû]t"
        r"|septembre|octobre|novembre|décembre)\b",
        re.IGNORECASE,
    ),  # French month names
    re.compile(
        r"\b(?:January|February|March|April|May|June|July|August"
        r"|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b",
        re.IGNORECASE,
    ),  # English month names
]

# Minimum number of distinct lines with date matches to trigger LLM splitting.
_SPLIT_TRIGGER_LINES = 2


def _lines_with_date(text: str) -> int:
    """Return the count of distinct lines that contain at least one date match."""
    count = 0
    for line in text.splitlines():
        if any(pat.search(line) for pat in _DATE_PATTERNS):
            count += 1
    return count


def _call_groq(text: str, groq_api_key: str, llm_model: str, llm_seed: int) -> list[str]:
    """Call the Groq LLM to split the evidence text; return original on any failure."""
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
        raw = response.choices[0].message.content.strip()
        # Strip Markdown code fences if the model wraps output.
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
        segments = json.loads(raw)
        if isinstance(segments, list) and all(isinstance(s, str) for s in segments):
            cleaned = [s.strip() for s in segments if s.strip()]
            if cleaned:
                return cleaned
    except Exception:  # noqa: BLE001 — fallback: treat as single segment
        pass
    return [text]


def _make_split_uuid(original_id: str, index: int, text: str) -> str:
    seed = f"event_split::{original_id}::{index}::{text[:80]}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, seed))


def split_evidence(
        record: EvidenceRecord,
        groq_api_key: str | None,
        llm_model: str,
        llm_seed: int = 42,
        debug: bool = False,
) -> list[EvidenceRecord]:
    """Return one or more EvidenceRecord items derived from a single source record.

    Implements an iterative splitting strategy:
    1. Check if dates exist in text via regex.
    2. If no dates, return single record (uses document/evidence date as TIMEPOINT).
    3. If dates exist, call Groq to split into events.
    4. Repeat on each new event until only one TIMEPOINT date remains.
    5. Safeguard: max iterations = initial count of date-containing lines.

    Each split record receives a new deterministic UUID, inherits the original
    ``metadata_rows``, and stores the source ``evidence_id`` in
    ``original_evidence_id`` for graph traceability.
    """
    if not groq_api_key:
        return [record]

    initial_date_lines = _lines_with_date(record.text)
    if initial_date_lines < _SPLIT_TRIGGER_LINES:
        return [record]

    max_iterations = max(initial_date_lines, 2)
    current_records = [record]

    for iteration in range(max_iterations):
        next_records: list[EvidenceRecord] = []

        for rec in current_records:
            date_lines = _lines_with_date(rec.text)
            if date_lines < _SPLIT_TRIGGER_LINES:
                next_records.append(rec)
                continue

            segments = _call_groq(text=rec.text, groq_api_key=groq_api_key, llm_model=llm_model, llm_seed=llm_seed)
            if len(segments) <= 1:
                next_records.append(rec)
                continue

            for i, segment in enumerate(segments):
                next_records.append(
                    EvidenceRecord(
                        evidence_id=_make_split_uuid(rec.evidence_id, i, segment),
                        text=segment,
                        metadata_rows=rec.metadata_rows,
                        original_evidence_id=rec.original_evidence_id or rec.evidence_id,
                    )
                )

        has_multi_temporal = any(_lines_with_date(rec.text) >= _SPLIT_TRIGGER_LINES for rec in next_records)
        current_records = next_records

        if not has_multi_temporal:
            break

    if debug and len(current_records) > 1:
        split_texts = [rec.text for rec in current_records]
        debug_write(debug, f"SPLIT: source={record.text}; segments={split_texts}")
    return current_records
