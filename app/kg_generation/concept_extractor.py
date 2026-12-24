"""Extract concept from DETAIL phrases by stripping numeric/monetary values.

A DETAIL phrase like "75 solo studio albums" or "$696.3 billion in private investment"
contains both a stable concept and a time-varying value. This module separates them.
"""
from __future__ import annotations

import re

_NUMBER = r"\d{1,3}(?:[\s,]\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?"
_MAG = r"(?:billion|million|thousand|trillion|bn|mn|k|m|b)"

# Robust amount detection for both decimal and thousands-separated forms.
_LEADING_AMOUNT_RE = re.compile(
    rf"^(?:~|about|around|approximately)?\s*(?:[$€£])?\s*(?:{_NUMBER})\s*(?:{_MAG})?\s+",
    re.IGNORECASE,
)
_TRAILING_AMOUNT_RE = re.compile(
    rf"\s+(?:[$€£])?\s*(?:{_NUMBER})\s*(?:{_MAG})?\s*$",
    re.IGNORECASE,
)
_LEADING_PERCENT_RE = re.compile(rf"^(?:{_NUMBER})\s*(?:%|percent|pct|basis points|bps)\s+", re.IGNORECASE)
_TRAILING_PERCENT_RE = re.compile(rf"\s+(?:{_NUMBER})\s*(?:%|percent|pct|basis points|bps)\s*$", re.IGNORECASE)
_CONNECTOR_RE = re.compile(r"^(?:of|in|at|for|to|from|the|a|an)\s+", re.IGNORECASE)
_ONLY_NUMERIC_RE = re.compile(rf"^(?:[$€£])?\s*(?:{_NUMBER})(?:\s*(?:%|percent|pct|{_MAG}))?$", re.IGNORECASE)
_HAS_ALPHA_RE = re.compile(r"[A-Za-z]")


def _strip_connectors(text: str) -> str:
    out = text.strip()
    while True:
        nxt = _CONNECTOR_RE.sub("", out).strip()
        if nxt == out:
            return out
        out = nxt


def extract_concept(detail_value: str, detail_category: str | None = None) -> str:
    """Extract the stable concept from a DETAIL phrase by removing numeric/monetary values.

    Args:
        detail_value: raw DETAIL phrase (e.g., "75 solo studio albums")
        detail_category: optional LLM-provided category hint (e.g., "measure")

    Returns:
        concept string with numbers/values stripped (e.g., "solo studio albums")
        or original string if no numeric pattern is detected
    """
    if not isinstance(detail_value, str):
        return str(detail_value).strip()

    text = detail_value.strip()
    if not text:
        return text

    out = re.sub(r"\s+", " ", text).strip()
    out = _LEADING_PERCENT_RE.sub("", out)
    out = _LEADING_AMOUNT_RE.sub("", out)
    out = _TRAILING_PERCENT_RE.sub("", out)
    out = _TRAILING_AMOUNT_RE.sub("", out)
    out = _strip_connectors(out)
    out = out.strip(" ,;:-")

    return out


def is_numeric_only(detail_value: str) -> bool:
    """Return True when the value is only a number/amount/percent with no concept text."""
    text = re.sub(r"\s+", " ", detail_value.strip())
    if not text:
        return True
    if _ONLY_NUMERIC_RE.fullmatch(text):
        return True
    return not bool(_HAS_ALPHA_RE.search(text))


def is_quantity_like(detail_value: str) -> bool:
    """Check if a DETAIL phrase is primarily numeric/value-bearing.

    Used to decide if a DETAIL should be excluded from certain dedup operations.
    """
    text = detail_value.strip()
    if not text:
        return False
    if is_numeric_only(text):
        return True

    alnum = re.sub(r"[^A-Za-z0-9]", "", text)
    if not alnum:
        return True
    numeric_chars = sum(1 for c in alnum if c.isdigit())
    return numeric_chars / len(alnum) > 0.6
