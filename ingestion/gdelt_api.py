"""GDELT 2.0 Doc API connector for historical Hindi OSINT news ingestion.

Fetches free historical Hindi news articles (sourcelang:hin) across configurable
time windows (e.g. 7d, 30d) without requiring an API key, and inserts them
idempotently into `raw_posts` with source_type='gdelt'.

Usage:
    python -m ingestion.gdelt_api
    python -m ingestion.gdelt_api --query "आरबीआई OR निफ्टी OR बैंक" --timespan 30d
"""

import argparse
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests

from ingestion.common import fetch_article_text, insert_entries, should_fetch_full_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
MAX_RETRIES = 3
BACKOFF_BASE = 2.0


def parse_gdelt_date(seendate: Optional[str]) -> Optional[datetime]:
    """Parse GDELT seendate format (e.g. '20261125T143000Z') to datetime."""
    if not seendate:
        return None
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(seendate.strip(), fmt)
        except ValueError:
            continue
    return None


def gdelt_articles_to_entries(
    articles: List[Dict[str, Any]],
    fetch_full_text: bool = False,
) -> List[Dict[str, Any]]:
    """Normalize GDELT article objects into insert_entries format."""
    normalized: List[Dict[str, Any]] = []
    for art in articles:
        title = (art.get("title") or "").strip()
        url = (art.get("url") or "").strip()
        if not title or not url:
            continue
        raw_text = title
        if fetch_full_text:
            body = fetch_article_text(url)
            if body:
                raw_text = f"{title}\n\n{body}"
        normalized.append(
            {
                "title": title,
                "link": url,
                "raw_text": raw_text,
                "published_at": parse_gdelt_date(art.get("seendate")),
            }
        )
    return normalized


def fetch_gdelt_articles(
    query: str,
    timespan: str = "14d",
    maxrecords: int = 100,
) -> List[Dict[str, Any]]:
    """Query GDELT 2.0 Doc API with retry-with-backoff."""
    full_query = f"({query}) sourcelang:hin" if "sourcelang:" not in query else query
    params = {
        "query": full_query,
        "mode": "ArtList",
        "format": "json",
        "timespan": timespan,
        "maxrecords": min(max(1, maxrecords), 250),
        "sort": "DateDesc",
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(GDELT_DOC_URL, params=params, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            return payload.get("articles", []) or []
        except Exception as exc:
            logger.warning(
                "GDELT fetch error (attempt %d/%d): %s", attempt, MAX_RETRIES, exc
            )
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE ** attempt)

    return []


def ingest_gdelt(
    query: str = "भारत OR आरबीआई OR बाजार OR बैंक",
    timespan: str = "14d",
    maxrecords: int = 100,
    fetch_full_text: Optional[bool] = None,
) -> Dict[str, int]:
    """Fetch and insert GDELT historical Hindi news into raw_posts."""
    articles = fetch_gdelt_articles(query=query, timespan=timespan, maxrecords=maxrecords)
    logger.info("Fetched %d articles from GDELT (timespan=%s).", len(articles), timespan)
    use_full = should_fetch_full_text(fetch_full_text)
    entries = gdelt_articles_to_entries(articles, fetch_full_text=use_full)
    stats = insert_entries(entries, source_type="gdelt")
    logger.info(
        "GDELT DONE — inserted: %d, skipped: %d, errors: %d",
        stats["inserted"], stats["skipped"], stats["errors"],
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest historical Hindi news via GDELT 2.0 API.")
    parser.add_argument(
        "--query",
        default="भारत OR आरबीआई OR बाजार OR बैंक",
        help="Search query (sourcelang:hin is appended automatically).",
    )
    parser.add_argument("--timespan", default="14d", help="GDELT timespan (e.g. 7d, 14d, 30d).")
    parser.add_argument("--maxrecords", type=int, default=100, help="Max articles (1-250).")
    parser.add_argument(
        "--full-text",
        action="store_true",
        default=None,
        help="Fetch full article body HTML for each GDELT link.",
    )
    args = parser.parse_args()

    ingest_gdelt(
        query=args.query,
        timespan=args.timespan,
        maxrecords=args.maxrecords,
        fetch_full_text=args.full_text,
    )


if __name__ == "__main__":
    main()
