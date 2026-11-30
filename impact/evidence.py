"""Lightweight sentence-level evidence extraction for Hindi/English news text."""

import re
from typing import List, Sequence

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।.?!])\s+|\n+")


def split_sentences(text: str) -> List[str]:
    """Split Hindi/English text into non-empty sentences."""
    if not text:
        return []
    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def extract_evidence_sentence(text: str, aliases: Sequence[str]) -> str:
    """Return the most relevant sentence mentioning any entity alias, or lead sentence."""
    sentences = split_sentences(text)
    if not sentences:
        return ""

    norm_aliases = [a.strip().lower() for a in aliases if a and a.strip()]
    for sent in sentences:
        sent_lower = sent.lower()
        if any(alias in sent_lower for alias in norm_aliases):
            return sent

    return sentences[0]
