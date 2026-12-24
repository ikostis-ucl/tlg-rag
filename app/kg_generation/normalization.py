from __future__ import annotations

import re
import unicodedata

_LEGAL_SUFFIXES = [
    r"\bInc\.?",
    r"\bIncorporated",
    r"\bLtd\.?",
    r"\bLimited",
    r"\bCorp\.?",
    r"\bCorporation",
    r"\bCompany",
    r"\bCo\.?",
    r"\bSA\b",
    r"\bSAS\b",
    r"\bSARL\b",
    r"\bSCI\b",
    r"\bGmbH\b",
    r"\bLLC\b",
    r"\bPLC\b",
]

_SUFFIX_PATTERN = re.compile("|".join(_LEGAL_SUFFIXES), re.IGNORECASE)
_BOUNDARY_PUNCTUATION = " .,;:-_()[]{}'\""


def normalize_entity_key(value: str, entity_type: str) -> str:
    """Enhanced normalization for ACTOR and DETAIL entities.

    Layer 1 exact deduplication uses this canonical form as the deterministic UUID seed.
    """
    normalized = value.strip().lower()

    nfd = unicodedata.normalize("NFD", normalized)
    normalized = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")

    normalized = re.sub(r"\s+", " ", normalized)

    if entity_type in {"company", "org", "contractor"}:
        normalized = _SUFFIX_PATTERN.sub("", normalized)
        normalized = re.sub(r"\s+", " ", normalized)

    normalized = normalized.strip(_BOUNDARY_PUNCTUATION)
    return normalized
