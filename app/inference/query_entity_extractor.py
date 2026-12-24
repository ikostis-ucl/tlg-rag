from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from langchain_groq import ChatGroq
from dateutil import parser as dateutil_parser

from .models import QueryEntityExtractionResult


def _strip_markdown_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    return text.strip()


def _extract_fenced_or_object_json(text: str) -> str:
    stripped = _strip_markdown_fences(text)
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    # Fallback for LLM responses that wrap JSON in prose and/or fenced blocks.
    fence_match = re.search(r"```(?:[a-zA-Z0-9_-]+)?\n([\s\S]*?)\n```", text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            return candidate

    object_match = re.search(r"\{[\s\S]*\}", text)
    if object_match:
        return object_match.group(0).strip()

    return stripped


def _coerce_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned:
            out.append(cleaned)
    return out

def _coerce_timepoint_list(value: Any) -> list[dict]:
    # Accepts a list of {"date": str, "indicator": str} objects.
    # Also supports legacy TIMEPOINT string arrays by assigning indicator="on".
    if not isinstance(value, list):
        return []
    out: list[dict] = []
    for item in value:
        if isinstance(item, dict):
            date = str(item.get("date", "")).strip()
            indicator = str(item.get("indicator", "")).strip().lower()
            if date and indicator in {"on", "before", "after"}:
                out.append({"date": date, "indicator": indicator})
            continue

        date = _extract_date_like_value(item)
        if date is not None:
            out.append({"date": date, "indicator": "on"})
    return out


_VALID_BOUNDS = frozenset({"before", "after", "none"})

_DATE_PATTERNS = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{4}/\d{1,2}/\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    re.compile(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)\s+\d{1,2},\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
        r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{4}-\d{2}\b"),
    re.compile(r"\b(?:19|20)\d{2}\b"),
)

_BEFORE_CUE_RE = re.compile(
    r"\b(earlier|previous|prior|preceding|former|before|until|up to|as of|at the time of)\b",
    re.IGNORECASE,
)
_AFTER_CUE_RE = re.compile(
    r"\b(later|subsequent|following|after|since|from then|thereafter)\b",
    re.IGNORECASE,
)


def _normalize_retriever_mode(mode: str) -> str:
    normalized = mode.strip().lower()
    if normalized in {"local", "local_retrieval"}:
        return "local"
    return "local"


def _extract_date_like_value(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None

    candidate: str | None = None
    for pattern in _DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            candidate = match.group(0).strip()
            break
    if candidate is None:
        return None

    try:
        dateutil_parser.parse(candidate)
        return candidate
    except Exception:
        return None


def _same_month(date_a: str, date_b: str) -> bool:
    """True if two date expressions fall in the same calendar month.

    Used to tell whether an extracted TIMEPOINT is merely the injected feeder
    dateline echoed back, as opposed to a genuine in-query date."""
    try:
        da = dateutil_parser.parse(date_a)
        db = dateutil_parser.parse(date_b)
        return (da.year, da.month) == (db.year, db.month)
    except Exception:
        return str(date_a)[:7] == str(date_b)[:7]


def _parse_extraction_json(raw_response: str) -> dict[str, object]:
    default: dict[str, object] = {"TIMEPOINT": [], "ACTOR": [], "DETAIL": [], "TIMEPOINT_BOUND": "none"}
    try:
        payload = json.loads(_extract_fenced_or_object_json(raw_response))
    except json.JSONDecodeError:
        return default
    if not isinstance(payload, dict):
        return default

    raw_bound = payload.get("TIMEPOINT_BOUND", "none")
    bound = str(raw_bound).strip().lower() if isinstance(raw_bound, str) else "none"
    if bound not in _VALID_BOUNDS:
        bound = "none"

    return {
        "TIMEPOINT": _coerce_timepoint_list(payload.get("TIMEPOINT")),
        "ACTOR": _coerce_string_list(payload.get("ACTOR")),
        "DETAIL": _coerce_string_list(payload.get("DETAIL")),
        "TIMEPOINT_BOUND": bound,
    }


def _infer_temporal_bound_from_query(query: str) -> str:
    has_before = bool(_BEFORE_CUE_RE.search(query))
    has_after = bool(_AFTER_CUE_RE.search(query))
    if has_before and not has_after:
        return "before"
    if has_after and not has_before:
        return "after"
    return "none"


def _normalize_timepoints_and_bound(
        *,
        finalized_query: str,
        timepoints: list[dict],
        parsed_bound: str,
) -> tuple[list[dict], str]:
    filtered: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for timepoint in timepoints:
        raw_date = timepoint.get("date")
        indicator = str(timepoint.get("indicator", "")).strip().lower()
        date_value = _extract_date_like_value(raw_date)
        if date_value is None or indicator not in {"on", "before", "after"}:
            continue
        key = (date_value, indicator)
        if key in seen:
            continue
        seen.add(key)
        filtered.append({"date": date_value, "indicator": indicator})

    inferred_bound = _infer_temporal_bound_from_query(finalized_query)
    bound = parsed_bound if parsed_bound in _VALID_BOUNDS else "none"
    if bound == "none" and inferred_bound in {"before", "after"}:
        bound = inferred_bound

    # Relative cues (e.g., "earlier report") should convert lone "on" dates
    # to a directional cutoff to avoid over-restrictive same-day filtering.
    if inferred_bound in {"before", "after"} and filtered and all(tp["indicator"] == "on" for tp in filtered):
        filtered = [{"date": tp["date"], "indicator": inferred_bound} for tp in filtered]
        bound = inferred_bound

    if bound == "none":
        indicators = {tp["indicator"] for tp in filtered}
        if indicators == {"before"}:
            bound = "before"
        elif indicators == {"after"}:
            bound = "after"

    return filtered, bound


class QueryEntityExtractor:
    """Extract TIMEPOINT/ACTOR/DETAIL mentions from a finalized query via LangChain+Groq."""

    def __init__(
            self,
            groq_api_key: str,
            llm_model: str,
            llm_seed: int = 42,
            llm_invoker: Callable[[str, str], str] | None = None,
    ) -> None:
        if not groq_api_key and llm_invoker is None:
            raise ValueError("groq_api_key is required when llm_invoker is not provided")

        self.groq_api_key = groq_api_key
        self.llm_model = llm_model
        self.llm_seed = llm_seed
        self._llm_invoker = llm_invoker or self._build_langchain_groq_invoker()

    def _build_langchain_groq_invoker(self) -> Callable[[str, str], str]:

        chat = ChatGroq(
            model=self.llm_model,
            api_key=self.groq_api_key,
            temperature=0.0,
            model_kwargs={"seed": self.llm_seed},
        )

        def _invoke(system_prompt: str, user_prompt: str) -> str:
            response = chat.invoke([
                ("system", system_prompt),
                ("human", user_prompt),
            ])
            if isinstance(response.content, str):
                return response.content
            if isinstance(response.content, list):
                text_parts: list[str] = []
                for block in response.content:
                    if isinstance(block, str):
                        text_parts.append(block)
                        continue
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        text_parts.append(block["text"])
                return "\n".join(text_parts)
            return str(response.content)

        return _invoke

    def extract(
            self,
            finalized_query: str,
            original_user_query: str,
            query_timestamp: str | None = None,
            retriever_mode: str = "local",
    ) -> QueryEntityExtractionResult:
        """
        Shared query extraction policy for all callers (inference / KG-oriented callers).
        Behavior differences are driven only by retriever mode.
        """
        from .prompts import query_entity_extraction as qeep
        timestamp = (query_timestamp or "").strip() or "none"
        normalized_mode = _normalize_retriever_mode(retriever_mode)
        system_prompt = qeep.SYSTEM_PROMPT_GLOBAL

        raw_response = self._llm_invoker(
            system_prompt,
            qeep.USER_PROMPT_TEMPLATE.format(finalized_query=finalized_query, cutting_date=timestamp),
        )
        parsed = _parse_extraction_json(raw_response)

        timepoints, timepoint_bound = _normalize_timepoints_and_bound(
            finalized_query=finalized_query,
            timepoints=parsed["TIMEPOINT"],
            parsed_bound=str(parsed["TIMEPOINT_BOUND"]),
        )

        # Local retrieval as-of anchoring. HoH/ConMM queries are answered as of
        # the feeder dateline. The extractor LLM frequently echoes that dateline
        # back as an "on" TIMEPOINT with TIMEPOINT_BOUND="none" (instead of the
        # prompted "before"), which silently disables the as-of chain collapse and
        # leaks a whole timeline thread. So whenever the query carries no explicit
        # *in-query* directional anchor, pin the dateline itself as a "before"
        # cutoff regardless of how the LLM tagged it. Genuine in-query dates or
        # directions (before/after) are left untouched.
        if normalized_mode == "local" and timestamp != "none":
            try:
                dateline = dateutil_parser.parse(timestamp).date().isoformat()
            except Exception:
                dateline = _extract_date_like_value(timestamp) or timestamp[:10]
            in_query_timepoints = [
                tp for tp in timepoints if not _same_month(tp["date"], dateline)
            ]
            has_explicit_direction = timepoint_bound in {"before", "after"} or any(
                tp["indicator"] in {"before", "after"} for tp in in_query_timepoints
            )
            if not in_query_timepoints and not has_explicit_direction:
                timepoints = [{"date": dateline, "indicator": "before"}]
                timepoint_bound = "before"

        return QueryEntityExtractionResult(
            original_user_query=original_user_query,
            finalized_query=finalized_query,
            timepoints=timepoints,
            actors=parsed["ACTOR"],
            details=parsed["DETAIL"],
            timepoint_bound=timepoint_bound,
        )
