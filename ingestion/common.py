"""Shared ingestion helpers for deduplication, outlet parsing, and batch DB inserts."""

import hashlib
import logging
import os
import re
from typing import Any, Dict, List
from urllib.parse import urlparse

import requests
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from db.models import RawPost, SessionLocal, SourceProfile

logger = logging.getLogger(__name__)


def compute_content_hash(title: str, link: str) -> str:
    """SHA-256 hash of title+link for content-based deduplication."""
    payload = f"{title}|{link}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_SUBDOMAIN_PREFIXES = (
    "www.",
    "m.",
    "mobile.",
    "amp.",
    "hindi.",
    "epaper.",
    "rss.",
    "feeds.",
    "beta.",
)

# Canonical publisher identity mapping independent of URL subdomain, TLD mirror, or display name.
OUTLET_ALIAS_MAP: Dict[str, str] = {
    # BBC
    "bbc": "bbc.com",
    "bbc hindi": "bbc.com",
    "bbc news hindi": "bbc.com",
    "bbc.com": "bbc.com",
    "bbc.co.uk": "bbc.com",
    "bbci.co.uk": "bbc.com",
    "bbc.in": "bbc.com",
    # Amar Ujala
    "amar ujala": "amarujala.com",
    "amarujala": "amarujala.com",
    "amarujala.com": "amarujala.com",
    # News18
    "news18": "news18.com",
    "news18 hindi": "news18.com",
    "news18 india": "news18.com",
    "news18.com": "news18.com",
    "news18.in": "news18.com",
    # Aaj Tak
    "aaj tak": "aajtak.in",
    "aajtak": "aajtak.in",
    "aajtak.in": "aajtak.in",
    "aajtak.intoday.in": "aajtak.in",
    # NDTV
    "ndtv": "ndtv.com",
    "ndtv india": "ndtv.com",
    "ndtv khabar": "ndtv.com",
    "khabar.ndtv.com": "ndtv.com",
    "ndtv.in": "ndtv.com",
    "ndtv.com": "ndtv.com",
    # ABP
    "abp": "abplive.com",
    "abp news": "abplive.com",
    "abp live": "abplive.com",
    "abpnews.abplive.in": "abplive.com",
    "abplive.com": "abplive.com",
    # Dainik Jagran
    "jagran": "jagran.com",
    "dainik jagran": "jagran.com",
    "jagran.com": "jagran.com",
    # Live Hindustan / Hindustan
    "live hindustan": "livehindustan.com",
    "livehindustan": "livehindustan.com",
    "livehindustan.com": "livehindustan.com",
    # Navbharat Times
    "navbharat times": "navbharattimes.indiatimes.com",
    "nbt": "navbharattimes.indiatimes.com",
    "nbt.in": "navbharattimes.indiatimes.com",
    "navbharattimes.indiatimes.com": "navbharattimes.indiatimes.com",
    # Zee News
    "zee news": "zeenews.india.com",
    "zeenews": "zeenews.india.com",
    "zeenews.com": "zeenews.india.com",
    "zeenews.india.com": "zeenews.india.com",
    # India TV
    "india tv": "indiatv.in",
    "indiatv": "indiatv.in",
    "indiatv.in": "indiatv.in",
    "indiatvnews.com": "indiatv.in",
    # Rajasthan Patrika
    "patrika": "patrika.com",
    "rajasthan patrika": "patrika.com",
    "patrika.com": "patrika.com",
    # Prabhasakshi
    "prabhasakshi": "prabhasakshi.com",
    "prabhasakshi.com": "prabhasakshi.com",
    # Official sources
    "pib": "pib.gov.in",
    "press information bureau": "pib.gov.in",
    "pib.gov.in": "pib.gov.in",
    "rbi": "rbi.org.in",
    "reserve bank of india": "rbi.org.in",
    "rbi.org.in": "rbi.org.in",
}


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


def _strip_host_prefixes(host: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _SUBDOMAIN_PREFIXES:
            if host.startswith(prefix) and len(host) > len(prefix):
                host = host[len(prefix):]
                changed = True
                break
    return host


def normalize_outlet_identity(
    source_or_outlet: str,
    source_type: str = "",
    default_outlet: str = "",
    explicit_outlet: str = "",
) -> str:
    """Normalize canonical publisher identity independently of article URL variants.

    Resolution order:
    1. Explicit outlet label/domain (when provided by feed/API metadata).
    2. Parsed URL host (with mobile/AMP/language subdomain stripping) or bare name.
    3. Canonical alias lookup via `OUTLET_ALIAS_MAP`.
    4. Fallback to `default_outlet` (also normalized) or `'unknown'`.
    """
    candidates = [explicit_outlet, source_or_outlet, default_outlet]
    for raw in candidates:
        text = (raw or "").strip()
        if not text:
            continue

        # Handle URLs (including bare host/path without scheme only if '/' present and '.' present)
        lower = text.lower()
        if lower in OUTLET_ALIAS_MAP:
            return OUTLET_ALIAS_MAP[lower]

        parsed = urlparse(text if "://" in text else (f"https://{text}" if "/" in text and "." in text.split("/")[0] else ""))
        host = parsed.netloc.lower().split(":")[0] if parsed.netloc else ""

        if host:
            if host in OUTLET_ALIAS_MAP:
                return OUTLET_ALIAS_MAP[host]
            stripped = _strip_host_prefixes(host)
            if stripped in OUTLET_ALIAS_MAP:
                return OUTLET_ALIAS_MAP[stripped]
            # Check parent domain if subdomain mirror (e.g. bangla.news18.com -> news18.com)
            parts = stripped.split(".")
            if len(parts) >= 3:
                parent = ".".join(parts[-2:])
                if parent in OUTLET_ALIAS_MAP:
                    return OUTLET_ALIAS_MAP[parent]
            return stripped

        # Non-URL publisher name / identifier
        cleaned = re.sub(r"\s+", " ", lower).strip()
        if cleaned in OUTLET_ALIAS_MAP:
            return OUTLET_ALIAS_MAP[cleaned]
        stripped_name = _strip_host_prefixes(cleaned)
        if stripped_name in OUTLET_ALIAS_MAP:
            return OUTLET_ALIAS_MAP[stripped_name]
        # Avoid treating 64-char hex hashes as outlet names
        if re.fullmatch(r"[0-9a-f]{32,64}", cleaned):
            continue
        if "." in cleaned and " " not in cleaned:
            return stripped_name
        # Plain editorial outlet slug/name without URL
        if source_type or explicit_outlet:
            return cleaned

    return "unknown"


_ARTICLE_HEADERS = {
    "User-Agent": "HindiOSINTBot/1.1 (+https://github.com/Mnthn2326/hindi-osint-pipeline)"
}


def should_fetch_full_text(explicit: bool | None = None) -> bool:
    """Return whether full-article HTML fetching is enabled."""
    if explicit is not None:
        return explicit
    return os.getenv("INGEST_FULL_TEXT", "false").strip().lower() in {"1", "true", "yes"}


def extract_article_body_from_html(
    html_content: str,
    min_length: int = 120,
    max_chars: int = 4000,
) -> str:
    """Extract main paragraph text from an HTML page, returning '' if too short."""
    if not html_content:
        return ""
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html_content, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
            tag.decompose()

        container = soup.find("article") or soup
        paragraphs = [
            re.sub(r"\s+", " ", p.get_text(" ", strip=True))
            for p in container.find_all("p")
        ]
        body = " ".join(p for p in paragraphs if len(p) >= 25)
    except Exception:
        body = re.sub(r"<[^>]+>", " ", html_content)
        body = re.sub(r"\s+", " ", body).strip()

    if len(body) < min_length:
        return ""
    return body[:max_chars].strip()


def fetch_article_text(url: str, timeout: int = 6) -> str:
    """Best-effort fetch and extract article body text from a URL."""
    if not url or not url.startswith(("http://", "https://")):
        return ""
    try:
        resp = requests.get(url, headers=_ARTICLE_HEADERS, timeout=timeout)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if "html" not in content_type and "xml" not in content_type and content_type:
            return ""
        return extract_article_body_from_html(resp.text)
    except Exception as exc:
        logger.debug("Full-text fetch skipped for %s: %s", url, exc)
        return ""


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
            outlet = normalize_outlet_identity(
                source_id,
                source_type=source_type,
                default_outlet=default_outlet,
                explicit_outlet=str(entry.get("outlet") or ""),
            )

            if outlet not in blocked_cache:
                blocked_cache[outlet] = is_outlet_blocked(session, outlet)
            post_status = "quarantined" if blocked_cache[outlet] else "pending"

            post = RawPost(
                source_id=source_id,
                outlet=outlet,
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
