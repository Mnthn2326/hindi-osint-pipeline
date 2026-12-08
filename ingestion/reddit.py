"""Reddit public JSON connector for Indian/Hindi OSINT discussions.

Fetches recent posts from configured subreddits in
ingestion/config/subreddits.json without requiring an API key, and inserts
them idempotently into `raw_posts` with source_type='reddit'.

Usage:
    python -m ingestion.reddit
    python -m ingestion.reddit --config ingestion/config/subreddits.json
"""

import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from ingestion.common import insert_entries

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

REDDIT_JSON_URL = "https://www.reddit.com/r/{subreddit}/{sort}.json"
REDDIT_HEADERS = {
    "User-Agent": "HindiOSINTBot/1.1 (by /u/hindi_osint_research)"
}
MAX_RETRIES = 3
BACKOFF_BASE = 2.0


def parse_reddit_timestamp(created_utc: Optional[float]) -> Optional[datetime]:
    """Convert Unix UTC epoch seconds to naive UTC datetime."""
    if created_utc is None:
        return None
    try:
        return datetime.fromtimestamp(float(created_utc), tz=timezone.utc).replace(tzinfo=None)
    except (TypeError, ValueError, OSError):
        return None


def reddit_posts_to_entries(children: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize Reddit listing children into insert_entries format."""
    entries: List[Dict[str, Any]] = []
    for child in children:
        data = child.get("data") if isinstance(child, dict) else None
        if not isinstance(data, dict):
            continue
        title = (data.get("title") or "").strip()
        permalink = (data.get("permalink") or "").strip()
        url = f"https://www.reddit.com{permalink}" if permalink else (data.get("url") or "").strip()
        if not title or not url:
            continue

        selftext = (data.get("selftext") or "").strip()
        raw_text = f"{title}\n\n{selftext}" if selftext else title
        entries.append(
            {
                "title": title,
                "link": url,
                "raw_text": raw_text,
                "published_at": parse_reddit_timestamp(data.get("created_utc")),
            }
        )
    return entries


def fetch_subreddit_posts(
    subreddit: str,
    sort: str = "new",
    limit: int = 25,
) -> List[Dict[str, Any]]:
    """Fetch posts from a public subreddit JSON listing with retry-with-backoff."""
    url = REDDIT_JSON_URL.format(subreddit=subreddit, sort=sort)
    params = {"limit": min(max(1, limit), 100)}

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, headers=REDDIT_HEADERS, params=params, timeout=10)
            resp.raise_for_status()
            payload = resp.json()
            return (payload.get("data") or {}).get("children", []) or []
        except Exception as exc:
            logger.warning(
                "Reddit r/%s fetch error (attempt %d/%d): %s",
                subreddit,
                attempt,
                MAX_RETRIES,
                exc,
            )
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE ** attempt)
    return []


def ingest_subreddit(subreddit: str, sort: str = "new", limit: int = 25) -> Dict[str, int]:
    """Fetch and insert posts from a single subreddit into raw_posts."""
    children = fetch_subreddit_posts(subreddit=subreddit, sort=sort, limit=limit)
    entries = reddit_posts_to_entries(children)
    stats = insert_entries(entries, source_type="reddit", default_outlet="reddit.com")
    logger.info(
        "Reddit r/%s — inserted: %d, skipped: %d, errors: %d",
        subreddit,
        stats["inserted"],
        stats["skipped"],
        stats["errors"],
    )
    return stats


def load_subreddits(config_path: str) -> List[Dict[str, Any]]:
    """Load subreddit configs from JSON file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {config_path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest public Reddit discussions into raw_posts.")
    parser.add_argument(
        "--config",
        default=os.path.join("ingestion", "config", "subreddits.json"),
        help="Path to JSON file with subreddit definitions.",
    )
    args = parser.parse_args()

    subreddits = load_subreddits(args.config)
    logger.info("Loaded %d subreddit(s) from %s", len(subreddits), args.config)

    totals = {"inserted": 0, "skipped": 0, "errors": 0}
    for sub in subreddits:
        stats = ingest_subreddit(
            subreddit=sub["subreddit"],
            sort=sub.get("sort", "new"),
            limit=int(sub.get("limit", 25)),
        )
        for k in totals:
            totals[k] += stats[k]

    logger.info(
        "REDDIT DONE — inserted: %d, skipped: %d, errors: %d",
        totals["inserted"],
        totals["skipped"],
        totals["errors"],
    )


if __name__ == "__main__":
    main()
