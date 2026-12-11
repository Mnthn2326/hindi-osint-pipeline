"""Entity extraction and resolution batch job (Phase 5).

Loads entity_dict.json and syncs it to the `entities` DB table.
Supports three extraction modes:
- 'ner_only': pretrained NER (`ai4bharat/IndicNER` with fallback) + span resolution.
- 'dict_only': ambiguity-guarded dictionary matching without NER.
- 'hybrid' (default): NER span extraction/resolution + ambiguity-guarded dictionary scan
  to capture domain concepts (Macro Indicators, Sectors, Indices) missed by standard NER.

Saves matched (event_id, entity_id) pairs into `event_entities`.
"""

import argparse
import json
import logging
import os
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from sqlalchemy.exc import SQLAlchemyError

from db.models import (
    Entity,
    Event,
    EventEntity,
    EventEntityConsensus,
    EventEntityImpact,
    EventPostMap,
    RawPost,
    SessionLocal,
)
from reproducibility import (
    build_hf_load_kwargs,
    get_inference_config,
    log_inference_config,
    set_global_seed,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

DICT_FILE = os.path.join("entities", "entity_dict.json")
CANDIDATES_FILE = os.path.join("entities", "discovered_candidates.json")
PRIMARY_NER_MODEL = os.getenv("NER_MODEL_NAME", "ai4bharat/IndicNER")
FALLBACK_NER_MODEL = "mirfan899/hindi-roberta-ner"
MODEL_NAME = PRIMARY_NER_MODEL
VALID_EXTRACTION_MODES = ("ner_only", "dict_only", "hybrid")
DEFAULT_EXTRACTION_MODE = os.getenv("ENTITY_EXTRACTION_MODE", "hybrid").strip().lower() or "hybrid"

# English short acronyms that collide with common words when lowercase
CASE_SENSITIVE_ACRONYMS = {"us", "up", "it", "sp", "ed", "mod"}

# Common Hindi/English words that double as entity aliases and require contextual cues
AMBIGUOUS_CONTEXT_CUES: Dict[str, re.Pattern] = {
    "आप": re.compile(r"(?:पार्टी|सरकार|केजरीवाल|विधायक|सांसद|चुनाव|नेता|गठबंधन|दिल्ली|आम आदमी)"),
    "सपा": re.compile(r"(?:पार्टी|अखिलेश|यादव|विधायक|सांसद|चुनाव|नेता|गठबंधन|समाजवादी)"),
    "सोना": re.compile(r"(?:कीमत|दाम|भाव|बाजार|खरीद|प्रति 10 ग्राम|एमसीएक्स|चांदी|गहने|gold)"),
    "दवा": re.compile(r"(?:कंपनी|कंपनियों|निर्माता|बाजार|फार्मा|सेक्टर|निर्यात|मंजूरी|एफडीए)"),
    "बिजली": re.compile(r"(?:कंपनी|उत्पादन|ग्रिड|सेक्टर|आपूर्ति|दर|टैरिफ|संकट|संयंत्र|मेगावाट)"),
    "बारिश": re.compile(r"(?:मौसम|मानसून|आईएमडी|चेतावनी|अलर्ट|फसल|किसान|बाढ़|जिला|राज्य)"),
    "निर्यात": re.compile(r"(?:निर्यातकों|आयात|व्यापार|शुल्क|ऑर्डर|डॉलर|बढ़ोतरी|गिरावट|नीति)"),
    "छात्र": re.compile(r"(?:परीक्षा|भर्ती|रोजगार|छात्रवृत्ति|विश्वविद्यालय|आयोग|प्रदर्शन|युवा)"),
}


def sync_entity_dict(session) -> dict:
    """Syncs entity_dict.json to DB and returns canonical alias -> entity_id map."""
    if not os.path.exists(DICT_FILE):
        logger.error("Dictionary file not found: %s", DICT_FILE)
        raise FileNotFoundError(f"Dictionary file not found: {DICT_FILE}")

    with open(DICT_FILE, "r", encoding="utf-8") as f:
        dict_data = json.load(f)

    alias_to_id: Dict[str, int] = {}

    for item in dict_data:
        canonical = item["canonical_name"]
        etype = item["entity_type"]
        aliases = item["aliases"]

        ent = session.query(Entity).filter(Entity.canonical_name == canonical).first()
        if not ent:
            ent = Entity(canonical_name=canonical, entity_type=etype, aliases=aliases)
            session.add(ent)
            session.flush()
        else:
            ent.entity_type = etype
            ent.aliases = aliases
            session.flush()

        for al in aliases:
            key = al.strip().lower()
            if key in alias_to_id and alias_to_id[key] != ent.entity_id:
                logger.warning(
                    "Duplicate alias '%s' mapped to entity_id=%d and %d; keeping first.",
                    key,
                    alias_to_id[key],
                    ent.entity_id,
                )
                continue
            alias_to_id[key] = ent.entity_id

    return alias_to_id


_BOUNDARY_CHARS = r"\s,.;:!?()\[\]\"'‘’“”।\-/"
_BOUNDARY_RE = rf"(?:^|(?<=[{_BOUNDARY_CHARS}]))"
_END_BOUNDARY_RE = rf"(?:$|(?=[{_BOUNDARY_CHARS}]))"


def compile_alias_matcher(alias_map: dict):
    """Pre-compile a zero-width boundary-safe regex across all aliases (longest-first)."""
    if not alias_map:
        return None
    sorted_aliases = sorted(alias_map.keys(), key=len, reverse=True)
    joined = "|".join(re.escape(al) for al in sorted_aliases)
    return re.compile(f"{_BOUNDARY_RE}({joined}){_END_BOUNDARY_RE}", re.IGNORECASE)


def _passes_ambiguity_guard(
    matched_surface: str,
    alias_key: str,
    context_text: str = "",
    entity_group: Optional[str] = None,
) -> bool:
    """Validate ambiguous short acronyms or common words using case, NER tag, or context cues."""
    if alias_key in CASE_SENSITIVE_ACRONYMS:
        # Pure lowercase ('us', 'up', 'it') is rejected unless NER tagged it as ORG/LOC
        if matched_surface.islower() and entity_group not in {"ORG", "LOC", "PER"}:
            return False

    cue_re = AMBIGUOUS_CONTEXT_CUES.get(alias_key)
    if cue_re is not None:
        if entity_group in {"ORG", "LOC", "PER"}:
            return True
        if context_text and cue_re.search(context_text):
            return True
        return False

    return True


def resolve_entity(
    word: str,
    alias_map: dict,
    compiled_matcher=None,
    entity_group: Optional[str] = None,
    context_text: str = "",
) -> int | None:
    """Resolve an extracted NER span to an entity ID with ambiguity-safe matching."""
    raw_word = (word or "").strip()
    word_lower = raw_word.lower()
    if not word_lower:
        return None

    # 1. Exact string match on aliases
    if word_lower in alias_map:
        if word_lower in CASE_SENSITIVE_ACRONYMS and raw_word.islower() and entity_group not in {"ORG", "LOC"}:
            return None
        return alias_map[word_lower]

    # 2. Longest-first boundary-safe regex match
    matcher = compiled_matcher if compiled_matcher is not None else compile_alias_matcher(alias_map)
    if matcher is not None:
        for m in matcher.finditer(raw_word):
            surface = m.group(1)
            key = surface.lower()
            if key in alias_map and _passes_ambiguity_guard(
                surface, key, context_text=context_text or raw_word, entity_group=entity_group
            ):
                return alias_map[key]

    # 3. Ambiguity-safe substring fallback:
    # Only map partial word -> alias if all matching aliases resolve to ONE unique entity_id.
    if len(word_lower) >= 4:
        matching_eids = {
            eid for alias, eid in alias_map.items() if word_lower in alias
        }
        if len(matching_eids) == 1:
            return next(iter(matching_eids))

    # Longest-first alias contained in extracted span (prevents short-stem hijacking)
    for alias in sorted(alias_map.keys(), key=len, reverse=True):
        if len(alias) >= 5 and alias in word_lower:
            return alias_map[alias]

    return None


def extract_dict_entities_from_text(
    text: str,
    alias_map: dict,
    compiled_matcher=None,
) -> Set[int]:
    """Scan raw text with boundary-safe longest-first dictionary matching and ambiguity guards."""
    if not text or not alias_map:
        return set()
    matcher = compiled_matcher if compiled_matcher is not None else compile_alias_matcher(alias_map)
    if matcher is None:
        return set()

    matched: Set[int] = set()
    for m in matcher.finditer(text):
        surface = m.group(1)
        key = surface.lower()
        eid = alias_map.get(key)
        if eid is None:
            continue
        if _passes_ambiguity_guard(surface, key, context_text=text, entity_group=None):
            matched.add(eid)
    return matched


def extract_entities_from_texts(
    texts: Sequence[str],
    alias_map: dict,
    mode: str = "hybrid",
    ner_pipeline: Any = None,
    compiled_matcher=None,
) -> Tuple[Set[int], Counter, Set[str]]:
    """Extract canonical entity IDs from texts under 'ner_only', 'dict_only', or 'hybrid'.

    Returns:
        (matched_entity_ids, unmatched_ner_counts, raw_ner_mentions)
    """
    if mode not in VALID_EXTRACTION_MODES:
        raise ValueError(f"Unsupported entity extraction mode '{mode}'. Expected {VALID_EXTRACTION_MODES}.")

    matcher = compiled_matcher if compiled_matcher is not None else compile_alias_matcher(alias_map)
    matched_ids: Set[int] = set()
    unmatched_counts: Counter = Counter()
    raw_ner_mentions: Set[str] = set()

    unique_texts = list(dict.fromkeys(t for t in texts if t))
    if not unique_texts:
        return matched_ids, unmatched_counts, raw_ner_mentions

    if mode in ("ner_only", "hybrid"):
        if ner_pipeline is None:
            raise ValueError(f"ner_pipeline is required for mode='{mode}'")
        batch_preds: List[List[Dict[str, Any]]] = []
        try:
            raw_preds = ner_pipeline(unique_texts)
            if unique_texts and raw_preds and isinstance(raw_preds[0], dict):
                batch_preds = [raw_preds]
            else:
                batch_preds = raw_preds
        except Exception as batch_exc:
            logger.warning("Batch NER failed (%s); falling back per-item.", batch_exc)
            for text in unique_texts:
                try:
                    batch_preds.append(ner_pipeline(text))
                except Exception as exc:
                    logger.error("Inference failed for text '%s...': %s", text[:30], exc)
                    batch_preds.append([])

        for text, preds in zip(unique_texts, batch_preds):
            for p in preds:
                word = (p.get("word") or "").strip()
                if not word:
                    continue
                raw_ner_mentions.add(word)
                ent_group = p.get("entity_group") or p.get("entity")
                eid = resolve_entity(
                    word,
                    alias_map,
                    compiled_matcher=matcher,
                    entity_group=ent_group,
                    context_text=text,
                )
                if eid is not None:
                    matched_ids.add(eid)
                else:
                    unmatched_counts[word] += 1

    if mode in ("dict_only", "hybrid"):
        for text in unique_texts:
            matched_ids.update(
                extract_dict_entities_from_text(text, alias_map, compiled_matcher=matcher)
            )

    return matched_ids, unmatched_counts, raw_ner_mentions


def save_discovered_candidates(
    unmatched_counts: Counter,
    path: str = CANDIDATES_FILE,
    min_count: int = 2,
    top_n: int = 50,
) -> list:
    """Persist frequent unmatched NER mentions for human-in-the-loop dictionary growth."""
    candidates = [
        {"mention": mention, "count": count}
        for mention, count in unmatched_counts.most_common(top_n)
        if count >= min_count and len(mention.strip()) >= 3
    ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(candidates, f, ensure_ascii=False, indent=2)
    return candidates


def _load_ner_pipeline():
    """Load configured NER model deterministically with fallback."""
    cfg = get_inference_config(
        stage="ner",
        model_env="NER_MODEL_NAME",
        default_model=PRIMARY_NER_MODEL,
        revision_env="NER_MODEL_REVISION",
    )
    set_global_seed(cfg.seed)
    log_inference_config(logger, cfg)
    load_kwargs = build_hf_load_kwargs(cfg)

    from transformers import pipeline

    device_idx = 0 if cfg.device == "cuda" else -1
    try:
        logger.info("Loading NER model %s...", cfg.model_name)
        return pipeline(
            "ner",
            model=cfg.model_name,
            aggregation_strategy="simple",
            device=device_idx,
            **load_kwargs,
        )
    except Exception as primary_exc:
        if cfg.model_name != FALLBACK_NER_MODEL:
            logger.warning(
                "Primary NER model %s failed (%s); falling back to %s.",
                cfg.model_name,
                primary_exc,
                FALLBACK_NER_MODEL,
            )
            return pipeline(
                "ner",
                model=FALLBACK_NER_MODEL,
                aggregation_strategy="simple",
                device=device_idx,
            )
        raise


def process_batch(mode: Optional[str] = None) -> None:
    effective_mode = (mode or DEFAULT_EXTRACTION_MODE).strip().lower()
    if effective_mode not in VALID_EXTRACTION_MODES:
        raise ValueError(f"Unsupported extraction mode '{effective_mode}'.")

    session = SessionLocal()
    try:
        alias_map = sync_entity_dict(session)
        logger.info("Clearing existing event_entities and downstream impacts/consensus for batch run...")
        session.query(EventEntityConsensus).delete()
        session.query(EventEntityImpact).delete()
        session.query(EventEntity).delete()
        session.commit()
    except Exception as e:
        logger.error("Failed to sync dictionary or wipe old links: %s", e)
        session.rollback()
        session.close()
        raise RuntimeError(f"Failed to sync dictionary or wipe old links: {e}") from e

    ner_pipeline = None
    if effective_mode in ("ner_only", "hybrid"):
        try:
            ner_pipeline = _load_ner_pipeline()
        except Exception as e:
            logger.error("Failed to load NER model: %s", e)
            session.close()
            raise RuntimeError(f"Failed to load NER model {PRIMARY_NER_MODEL}: {e}") from e

    try:
        events = session.query(Event).order_by(Event.event_id).all()
        if not events:
            logger.info("No events found to process.")
            return

        logger.info("Extracting entities (mode=%s) for %d events...", effective_mode, len(events))
        total_matches = 0
        compiled_matcher = compile_alias_matcher(alias_map)
        unmatched_counts: Counter = Counter()

        for event in events:
            texts = [event.representative_text]
            linked_posts = (
                session.query(RawPost.cleaned_text)
                .join(EventPostMap, EventPostMap.post_id == RawPost.post_id)
                .filter(EventPostMap.event_id == event.event_id)
                .order_by(RawPost.post_id)
                .all()
            )
            for p in linked_posts:
                if p.cleaned_text:
                    texts.append(p.cleaned_text)

            matched_entity_ids, ev_unmatched, _ = extract_entities_from_texts(
                texts=texts,
                alias_map=alias_map,
                mode=effective_mode,
                ner_pipeline=ner_pipeline,
                compiled_matcher=compiled_matcher,
            )
            unmatched_counts.update(ev_unmatched)

            if matched_entity_ids:
                sorted_eids = sorted(matched_entity_ids)
                resolved_entities = (
                    session.query(Entity.canonical_name)
                    .filter(Entity.entity_id.in_(sorted_eids))
                    .all()
                )
                resolved_names = [row[0] for row in resolved_entities]

                logger.info(
                    "Event %d matched %d entities: %s",
                    event.event_id,
                    len(sorted_eids),
                    resolved_names,
                )

                for eid in sorted_eids:
                    session.add(EventEntity(event_id=event.event_id, entity_id=eid))
                    total_matches += 1

        session.commit()
        saved_candidates = save_discovered_candidates(unmatched_counts)
        logger.info(
            "Successfully mapped %d event-entity pairs (discovered %d frequent unmatched candidates).",
            total_matches,
            len(saved_candidates),
        )

    except SQLAlchemyError as exc:
        session.rollback()
        logger.error("Database error during extraction: %s", exc)
    finally:
        session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and resolve entities for clustered events.")
    parser.add_argument(
        "--mode",
        choices=VALID_EXTRACTION_MODES,
        default=None,
        help="Extraction mode: ner_only, dict_only, or hybrid (default).",
    )
    args = parser.parse_args()
    process_batch(mode=args.mode)


if __name__ == "__main__":
    main()
