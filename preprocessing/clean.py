"""Preprocessing batch job (Phase 3).

Reads raw_posts where status='pending' and cleaned_text is NULL.
- Strips HTML and normalizes whitespace.
- Dedupes near-identical text (exact match after cleaning).
- Runs language ID (langdetect).
- Keeps only Hindi / Hindi-English code-mixed rows (status='kept').
- Marks others as status='skipped_non_hindi', 'skipped_duplicate', etc.

Usage:
    python -m preprocessing.clean
"""

import hashlib
import html
import logging
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Set

from langdetect import DetectorFactory, LangDetectException, detect_langs
from sqlalchemy.exc import SQLAlchemyError

from db.models import RawPost, SessionLocal
from ingestion.common import normalize_outlet_identity
from preprocessing.dedup import DEFAULT_HYBRID_THRESHOLD, is_near_duplicate

# Ensure deterministic langdetect results across runs
DetectorFactory.seed = 0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

DEVANAGARI_REGEX = re.compile(r"[\u0900-\u097F]")


def _compute_cleaned_hash(text: str) -> str:
    """SHA-256 hash of cleaned text for deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_text(raw_text: str) -> str:
    """Strip HTML, unescape entities, and normalize whitespace."""
    text = html.unescape(raw_text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_allowed_languages() -> Set[str]:
    """Return set of allowed ISO language codes from OSINT_LANGUAGES (default: {'hi'})."""
    raw = os.getenv("OSINT_LANGUAGES", "hi").strip()
    langs = {code.strip().lower() for code in raw.split(",") if code.strip()}
    return langs or {"hi"}


def is_hindi_or_codemixed(text: str, allowed_languages: Optional[Set[str]] = None) -> bool:
    """Determine if text matches target OSINT languages (default: Hindi / code-mixed).

    Uses langdetect. Since code-mixed text or short Devanagari text can
    sometimes be misclassified as Marathi (mr) or Nepali (ne) due to
    shared script, we use a heuristic combination.
    """
    target_langs = allowed_languages if allowed_languages is not None else get_allowed_languages()
    has_devanagari = bool(DEVANAGARI_REGEX.search(text))

    try:
        DetectorFactory.seed = 0
        langs = detect_langs(text)
        for lang_res in langs:
            if lang_res.lang in target_langs:
                return True
            # If it has Devanagari script and is classified as mr/ne/en,
            # it's likely Hindi code-mixed or regional variation of our target data
            if "hi" in target_langs and has_devanagari and lang_res.lang in ("mr", "ne", "en"):
                return True
    except LangDetectException:
        pass

    # Fallback: if Hindi is enabled and langdetect fails but we have Devanagari, keep it
    return ("hi" in target_langs) and has_devanagari


def _get_dedup_config() -> tuple[str, float]:
    method = os.getenv("DEDUP_METHOD", "hybrid").strip().lower() or "hybrid"
    raw_thresh = os.getenv("DEDUP_THRESHOLD", str(DEFAULT_HYBRID_THRESHOLD)).strip()
    try:
        threshold = float(raw_thresh)
    except ValueError:
        threshold = DEFAULT_HYBRID_THRESHOLD
    return method, threshold


def process_batch(
    near_dedup_method: Optional[str] = None,
    near_dedup_threshold: Optional[float] = None,
) -> None:
    """Run preprocessing on all pending posts."""
    cfg_method, cfg_threshold = _get_dedup_config()
    method = near_dedup_method or cfg_method
    threshold = cfg_threshold if near_dedup_threshold is None else float(near_dedup_threshold)

    session = SessionLocal()

    try:
        # Stream pending posts in chunks to bound memory usage
        posts = (
            session.query(RawPost)
            .filter(RawPost.status == "pending")
            .order_by(RawPost.post_id)
            .yield_per(1000)
        )
        processed_count = 0

        # Track exact hashes across all outlets, and kept texts per outlet for same-outlet near-dedup
        seen_hashes_in_batch: Set[str] = set()
        kept_texts_by_outlet: Dict[str, List[str]] = defaultdict(list)
        loaded_outlet_cache: Set[str] = set()

        kept_count = 0
        skipped_count = 0

        for post in posts:
            processed_count += 1
            outlet = getattr(post, "outlet", None) or normalize_outlet_identity(
                post.source_id, source_type=getattr(post, "source_type", "")
            )
            post.outlet = outlet

            cleaned = clean_text(post.raw_text)

            if not cleaned:
                post.status = "skipped_empty"
                skipped_count += 1
                continue

            cleaned_hash = _compute_cleaned_hash(cleaned)

            if cleaned_hash in seen_hashes_in_batch:
                post.status = "skipped_duplicate"
                skipped_count += 1
                continue

            # DB-level exact dedup check for previously kept posts
            existing = session.query(RawPost.post_id).filter(
                RawPost.cleaned_text_hash == cleaned_hash
            ).first()

            if existing:
                post.status = "skipped_duplicate"
                skipped_count += 1
                continue

            if not is_hindi_or_codemixed(cleaned):
                post.status = "skipped_non_hindi"
                skipped_count += 1
                continue

            # Same-outlet near-duplicate check (cross-outlet syndication is kept for consensus discounting)
            if outlet not in loaded_outlet_cache:
                prev_rows = (
                    session.query(RawPost.cleaned_text)
                    .filter(
                        RawPost.status == "kept",
                        RawPost.outlet == outlet,
                        RawPost.cleaned_text.is_not(None),
                    )
                    .all()
                )
                kept_texts_by_outlet[outlet].extend(r[0] for r in prev_rows if r[0])
                loaded_outlet_cache.add(outlet)

            if any(
                is_near_duplicate(cleaned, prev_txt, method=method, threshold=threshold)
                for prev_txt in kept_texts_by_outlet[outlet]
            ):
                post.status = "skipped_duplicate"
                skipped_count += 1
                continue

            # Passed all checks: mark as kept
            post.cleaned_text = cleaned
            post.cleaned_text_hash = cleaned_hash
            post.status = "kept"
            seen_hashes_in_batch.add(cleaned_hash)
            kept_texts_by_outlet[outlet].append(cleaned)
            kept_count += 1

        if processed_count == 0:
            logger.info("No pending posts to process.")
            return

        # Commit batch per rules.md §3
        session.commit()

        logger.info(
            "Batch complete. Kept: %d, Skipped: %d (Total: %d)",
            kept_count, skipped_count, processed_count
        )

    except SQLAlchemyError as exc:
        session.rollback()
        logger.error("DB error during preprocessing batch: %s", exc)
    finally:
        session.close()


def main() -> None:
    """CLI entry point."""
    logger.info("Starting preprocessing job...")
    process_batch()


if __name__ == "__main__":
    main()
