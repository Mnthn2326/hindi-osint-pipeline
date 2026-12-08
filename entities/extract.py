"""Entity extraction and resolution batch job (Phase 5).

Loads entity_dict.json and syncs it to the `entities` DB table.
Uses mirfan899/hindi-roberta-ner to extract entities from event texts.
Resolves mentions to canonical entity IDs using string matching against aliases.
Saves matched (event_id, entity_id) pairs into `event_entities`.

Assumption per rules.md §1 (idempotency):
Wipes existing `event_entities` before processing batch to allow safe re-runs.
"""

import json
import logging
import os
import re
from collections import Counter

from sqlalchemy.exc import SQLAlchemyError

from db.models import Entity, Event, EventEntity, EventEntityConsensus, EventEntityImpact, EventPostMap, RawPost, SessionLocal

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


def sync_entity_dict(session) -> dict:
    """Syncs entity_dict.json to DB and returns alias -> entity_id map."""
    if not os.path.exists(DICT_FILE):
        logger.error("Dictionary file not found: %s", DICT_FILE)
        raise FileNotFoundError(f"Dictionary file not found: {DICT_FILE}")

    with open(DICT_FILE, "r", encoding="utf-8") as f:
        dict_data = json.load(f)

    alias_to_id = {}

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
            ent.aliases = aliases
            session.flush()

        for al in aliases:
            # Lowercase string match mapping
            alias_to_id[al.lower()] = ent.entity_id

    return alias_to_id


_BOUNDARY_RE = r"(?:^|[\s,.;:!?()\[\]\"'‘’“”।\-/])"
_END_BOUNDARY_RE = r"(?:$|[\s,.;:!?()\[\]\"'‘’“”।\-/])"


def compile_alias_matcher(alias_map: dict):
    """Pre-compile a single boundary-safe regex across all aliases for fast matching."""
    if not alias_map:
        return None
    # Sort longest-first so multi-word aliases match before shorter substrings
    sorted_aliases = sorted(alias_map.keys(), key=len, reverse=True)
    joined = "|".join(re.escape(al) for al in sorted_aliases)
    return re.compile(f"{_BOUNDARY_RE}({joined}){_END_BOUNDARY_RE}")


def resolve_entity(word: str, alias_map: dict, compiled_matcher=None) -> int | None:
    """Resolve an extracted word to an entity ID using exact or boundary-safe matching."""
    word_lower = word.strip().lower()
    if not word_lower:
        return None

    # 1. Exact string match on aliases
    if word_lower in alias_map:
        return alias_map[word_lower]

    # 2. Fast pre-compiled boundary match when available
    if compiled_matcher is not None:
        m = compiled_matcher.search(word_lower)
        if m:
            return alias_map.get(m.group(1))
    else:
        for alias, eid in alias_map.items():
            if re.search(_BOUNDARY_RE + re.escape(alias) + _END_BOUNDARY_RE, word_lower):
                return eid

    # 3. Length-guarded substring match
    # Avoids false positives on short aliases like "आप", "सपा", "us", "up", "it"
    for alias, eid in alias_map.items():
        if len(word_lower) >= 4 and word_lower in alias:
            return eid
        if len(alias) >= 5 and alias in word_lower:
            return eid

    return None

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
    """Load configured NER model with fallback to mirfan899/hindi-roberta-ner."""
    from transformers import pipeline

    try:
        logger.info("Loading NER model %s...", PRIMARY_NER_MODEL)
        return pipeline("ner", model=PRIMARY_NER_MODEL, aggregation_strategy="simple")
    except Exception as primary_exc:
        if PRIMARY_NER_MODEL != FALLBACK_NER_MODEL:
            logger.warning(
                "Primary NER model %s failed (%s); falling back to %s.",
                PRIMARY_NER_MODEL,
                primary_exc,
                FALLBACK_NER_MODEL,
            )
            return pipeline("ner", model=FALLBACK_NER_MODEL, aggregation_strategy="simple")
        raise


def process_batch():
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

    try:
        ner_pipeline = _load_ner_pipeline()
    except Exception as e:
        logger.error("Failed to load NER model: %s", e)
        session.close()
        raise RuntimeError(f"Failed to load NER model {PRIMARY_NER_MODEL}: {e}") from e

    events = session.query(Event).all()
    if not events:
        logger.info("No events found to process.")
        return

    logger.info("Extracting entities for %d events...", len(events))
    total_matches = 0
    compiled_matcher = compile_alias_matcher(alias_map)
    unmatched_counts: Counter = Counter()

    try:
        for event in events:
            # 1. Gather all unique texts for this event
            texts = [event.representative_text]
            linked_posts = (
                session.query(RawPost.cleaned_text)
                .join(EventPostMap, EventPostMap.post_id == RawPost.post_id)
                .filter(EventPostMap.event_id == event.event_id)
                .all()
            )
            for p in linked_posts:
                if p.cleaned_text:
                    texts.append(p.cleaned_text)

            unique_texts = list(dict.fromkeys(t for t in texts if t))
            matched_entity_ids = set()

            # 2. Batch NER inference with per-item fallback
            batch_preds = []
            try:
                raw_preds = ner_pipeline(unique_texts)
                # pipeline(list[str]) returns list[list[dict]] (or list[dict] for single)
                if unique_texts and raw_preds and isinstance(raw_preds[0], dict):
                    batch_preds = [raw_preds]
                else:
                    batch_preds = raw_preds
            except Exception as batch_exc:
                logger.warning("Batch NER failed for event %d (%s); falling back per-item.", event.event_id, batch_exc)
                for text in unique_texts:
                    try:
                        batch_preds.append(ner_pipeline(text))
                    except Exception as e:
                        logger.error("Inference failed for text '%s...': %s", text[:30], e)

            for preds in batch_preds:
                for p in preds:
                    word = p.get("word", "").strip()
                    if not word:
                        continue

                    eid = resolve_entity(word, alias_map, compiled_matcher=compiled_matcher)
                    if eid is not None:
                        matched_entity_ids.add(eid)
                    else:
                        unmatched_counts[word] += 1
                        logger.debug("Unmatched entity mention: '%s'", word)

            # 3. Store matched entities
            if matched_entity_ids:
                # Resolve names in a single query for cleaner logging
                resolved_entities = session.query(Entity.canonical_name).filter(Entity.entity_id.in_(matched_entity_ids)).all()
                resolved_names = [row[0] for row in resolved_entities]

                logger.info(
                    "Event %d matched %d entities: %s",
                    event.event_id,
                    len(matched_entity_ids),
                    resolved_names,
                )

                for eid in matched_entity_ids:
                    ee = EventEntity(event_id=event.event_id, entity_id=eid)
                    session.add(ee)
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


if __name__ == "__main__":
    process_batch()
