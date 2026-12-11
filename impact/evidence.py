"""Entity-conditioned context and sentence-level evidence extraction."""

import re
from dataclasses import dataclass
from typing import List, Sequence, Set

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।.?!])\s+|\n+")
_START_BOUNDARY_RE = r"(?:^|[\s,.;:!?()\[\]\"'‘’“”।\-/])"
_END_BOUNDARY_RE = r"(?:$|[\s,.;:!?()\[\]\"'‘’“”।\-/])"

# Contrast, negation, and attribution continuation cues in Hindi/English news
_DISCOURSE_CONTINUATION_RE = re.compile(
    r"^\s*(?:"
    r"हालांकि|लेकिन|मगर|परंतु|परन्तु|किंतु|किन्तु|इसके विपरीत|इसके बावजूद|बल्कि|दरअसल|"
    r"ऐसा नहीं|नहीं|खंडन|खारिज|खारीज|उन्होंने कहा|अधिकारियों ने|मंत्रालय ने|प्रवक्ता ने|"
    r"विशेषज्ञों|विश्लेषकों|इस फैसले से|इसके चलते|इससे|"
    r"however|but|yet|although|though|despite|contrary|nevertheless|instead|"
    r"denied|rejected|officials said|analysts|according to"
    r")(?:$|[\s,.;:!?।\-])",
    re.IGNORECASE,
)

_ATTRIBUTION_LEAD_RE = re.compile(
    r"(?:के अनुसार|के मुताबिक|ने कहा|ने बताया|ने आरोप लगाया|ने चेतावनी दी|बयान में|रिपोर्ट के अनुसार|"
    r"according to|officials said|analysts said|reported that)\s*[:,\-–—]?\s*$",
    re.IGNORECASE,
)

VALID_CONTEXT_MODES = ("full", "target_sentence", "window")


@dataclass(frozen=True)
class EntityContext:
    """Extracted NLI premise text and supporting evidence for an (article, entity) pair."""

    context_text: str
    evidence_sentence: str
    evidence_sentences: List[str]
    matched_indices: List[int]
    has_direct_mention: bool


def split_sentences(text: str) -> List[str]:
    """Split Hindi/English text into non-empty sentences."""
    if not text:
        return []
    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def _compile_alias_patterns(aliases: Sequence[str]) -> List[re.Pattern]:
    """Compile boundary-safe regex patterns for entity aliases (longest first)."""
    cleaned = sorted(
        {a.strip() for a in aliases if a and a.strip()},
        key=len,
        reverse=True,
    )
    patterns: List[re.Pattern] = []
    for alias in cleaned:
        escaped = re.escape(alias)
        is_ascii = alias.isascii()
        if len(alias) < 4 or is_ascii:
            # Strict boundary on both ends for short aliases and ASCII tokens (e.g. 'US', 'आप', 'bank')
            pat = re.compile(f"{_START_BOUNDARY_RE}{escaped}{_END_BOUNDARY_RE}", re.IGNORECASE)
        else:
            # Allow Hindi inflectional suffixes after >= 4-char Devanagari stems while requiring word start
            pat = re.compile(f"{_START_BOUNDARY_RE}{escaped}", re.IGNORECASE)
        patterns.append(pat)
    return patterns


def find_entity_sentence_indices(
    sentences: Sequence[str],
    aliases: Sequence[str],
) -> List[int]:
    """Return sorted indices of sentences mentioning any entity alias."""
    if not sentences or not aliases:
        return []
    patterns = _compile_alias_patterns(aliases)
    if not patterns:
        return []

    matched: List[int] = []
    for idx, sent in enumerate(sentences):
        if any(pat.search(sent) for pat in patterns):
            matched.append(idx)
    return matched


def extract_evidence_sentence(text: str, aliases: Sequence[str]) -> str:
    """Return the most relevant sentence mentioning any entity alias, or lead sentence."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    indices = find_entity_sentence_indices(sentences, aliases)
    if indices:
        return sentences[indices[0]]
    return sentences[0]


def _truncate_sentences(selected: Sequence[str], max_chars: int) -> str:
    """Join sentences cleanly without exceeding `max_chars` (preserving at least the first)."""
    if not selected:
        return ""
    if max_chars <= 0:
        return " ".join(selected)
    out: List[str] = []
    total = 0
    for sent in selected:
        extra = len(sent) + (1 if out else 0)
        if out and total + extra > max_chars:
            break
        out.append(sent)
        total += extra
    return " ".join(out)


def extract_entity_context(
    text: str,
    aliases: Sequence[str],
    mode: str = "window",
    window_before: int = 1,
    window_after: int = 1,
    max_chars: int = 1500,
) -> EntityContext:
    """Extract entity-conditioned NLI context and supporting evidence sentences.

    Modes:
    - 'full': full article text (baseline).
    - 'target_sentence': only sentences directly mentioning the target entity.
    - 'window': target sentence(s) plus surrounding context (`window_before`/`window_after`)
      and discourse continuation extension for negation, contrast, and attribution.
    """
    if mode not in VALID_CONTEXT_MODES:
        raise ValueError(f"Unsupported context mode '{mode}'. Expected one of {VALID_CONTEXT_MODES}.")

    sentences = split_sentences(text)
    if not sentences:
        return EntityContext(
            context_text="",
            evidence_sentence="",
            evidence_sentences=[],
            matched_indices=[],
            has_direct_mention=False,
        )

    matched_indices = find_entity_sentence_indices(sentences, aliases)
    has_direct = bool(matched_indices)
    effective_indices = matched_indices if has_direct else [0]
    evidence_sentences = [sentences[i] for i in effective_indices]
    primary_evidence = evidence_sentences[0]

    if mode == "full":
        context_text = text.strip()
        if max_chars > 0 and len(context_text) > max_chars:
            context_text = context_text[:max_chars].strip()
        return EntityContext(
            context_text=context_text,
            evidence_sentence=primary_evidence,
            evidence_sentences=evidence_sentences,
            matched_indices=matched_indices,
            has_direct_mention=has_direct,
        )

    if mode == "target_sentence":
        context_text = _truncate_sentences(evidence_sentences, max_chars=max_chars)
        return EntityContext(
            context_text=context_text,
            evidence_sentence=primary_evidence,
            evidence_sentences=evidence_sentences,
            matched_indices=matched_indices,
            has_direct_mention=has_direct,
        )

    # mode == "window": preserve surrounding context, negation, contrast, and attribution
    selected_idx: Set[int] = set()
    n = len(sentences)
    for idx in effective_indices:
        left = max(0, idx - max(0, window_before))
        right = min(n - 1, idx + max(0, window_after))

        # Extend left if preceding boundary sentence ends with attribution framing
        if left > 0 and _ATTRIBUTION_LEAD_RE.search(sentences[left - 1]):
            left -= 1

        # Extend right if next sentence begins with negation/contrast/attribution cue
        if right + 1 < n and _DISCOURSE_CONTINUATION_RE.search(sentences[right + 1]):
            right += 1

        for j in range(left, right + 1):
            selected_idx.add(j)

    ordered = [sentences[j] for j in sorted(selected_idx)]
    context_text = _truncate_sentences(ordered, max_chars=max_chars)
    return EntityContext(
        context_text=context_text,
        evidence_sentence=primary_evidence,
        evidence_sentences=evidence_sentences,
        matched_indices=matched_indices,
        has_direct_mention=has_direct,
    )
