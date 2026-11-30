"""Shared ingestion helpers for deduplication, outlet parsing, and batch DB inserts."""

import hashlib
import logging
from typing import Any, Dict, List
from urllib.parse import urlparse

from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from db.models import RawPost, SessionLocal, SourceProfile

logger = logging.getLogger(__name__)


def compute_content_hash(title: str, link: str) -> str:
    """SHA-256 hash of title+link for content-based deduplication."""
    payload = f"{title}|{link}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_outlet(source_id: str) -> str:
    """Extract normalized outlet domain from a source URL or identifier."""
    if not source_id:
        return "unknown"
    parsed = urlparse(source_id.strip())
    host = parsed.netloc.lower()
    if not host:
        return "unknown"
    if host.startswith("www."):
        host = host[4:]
    return host


def is_outlet_blocked(session, outlet: str) -> bool:
    """Check whether an outlet is marked 'blocked' in source_profiles."""
    try:
        profile = (
            session.query(SourceProfile)
            .filter(SourceProfile.outlet == outlet)
            .first()
        )
        return bool(profile and profile.status == "blocked")
    except SQLAlchemyError as exc:
        session.rollback()
        logger.debug("Skipping source_profiles check: %s", exc)
        return False


def insert_entries(
    entries: List[Dict[str, Any]],
    source_type: str,
    default_outlet: str = "",
) -> Dict[str, int]:
    """Idempotently batch-insert normalized entries into raw_posts.

    Each entry dict expects: title, link, raw_text, published_at (optional).
    """
    stats: Dict[str, int] = {"inserted": 0, "skipped": 0, "errors": 0}
    if not entries:
        return stats

    session = SessionLocal()
    try:
        blocked_cache: Dict[str, bool] = {}

        for entry in entries:
            title = (entry.get("title") or "").strip()
            link = (entry.get("link") or "").strip()
            raw_text = (entry.get("raw_text") or "").strip()

            if (not title and not link) or not raw_text:
                stats["errors"] += 1
                continue

            content_hash = compute_content_hash(title, link)
            existing = (
                session.query(RawPost.post_id)
                .filter(RawPost.content_hash == content_hash)
                .first()
            )
            if existing:
                stats["skipped"] += 1
                continue

            source_id = link or content_hash
            outlet = extract_outlet(source_id)
            if outlet == "unknown" and default_outlet:
                outlet = default_outlet

            if outlet not in blocked_cache:
                blocked_cache[outlet] = is_outlet_blocked(session, outlet)
            post_status = "quarantined" if blocked_cache[outlet] else "pending"

            post = RawPost(
                source_id=source_id,
                source_type=source_type,
                raw_text=raw_text,
                status=post_status,
                published_at=entry.get("published_at"),
                content_hash=content_hash,
            )
            session.add(post)
            stats["inserted"] += 1

        session.commit()
    except (IntegrityError, SQLAlchemyError) as exc:
        session.rollback()
        logger.error("DB error during %s batch insert: %s", source_type, exc)
        stats["errors"] += stats["inserted"]
        stats["inserted"] = 0
    finally:
        session.close()

    return stats
