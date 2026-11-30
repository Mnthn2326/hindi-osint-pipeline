"""YouTube Channel RSS + Transcript ingestion connector.

Fetches latest videos from YouTube channel RSS feeds configured in
ingestion/config/youtube_channels.json, optionally retrieves Hindi/English
captions via youtube-transcript-api (if installed), and inserts into raw_posts
with source_type='youtube'.

Usage:
    python -m ingestion.youtube_rss
    python -m ingestion.youtube_rss --config ingestion/config/youtube_channels.json
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from ingestion.common import insert_entries
from ingestion.news_rss import _parse_published, fetch_feed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

YOUTUBE_FEED_URL = "https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"


def extract_video_id(entry: Dict[str, Any]) -> Optional[str]:
    """Extract YouTube video ID from feed entry fields or watch URL."""
    vid = (entry.get("yt_videoid") or "").strip()
    if vid:
        return vid

    link = (entry.get("link") or "").strip()
    if not link:
        return None
    parsed = urlparse(link)
    qs = parse_qs(parsed.query)
    if "v" in qs and qs["v"]:
        return qs["v"][0]
    return None


def fetch_transcript_text(video_id: str) -> str:
    """Fetch Hindi/English transcript text if youtube-transcript-api is installed."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return ""

    try:
        segments = YouTubeTranscriptApi.get_transcript(video_id, languages=["hi", "en"])
        return " ".join(seg.get("text", "").strip() for seg in segments if seg.get("text"))
    except Exception as exc:
        logger.debug("No transcript for video %s: %s", video_id, exc)
        return ""


def build_youtube_raw_text(entry: Dict[str, Any], transcript: str = "") -> str:
    """Assemble raw_text from video title, description, and optional transcript."""
    parts: List[str] = []
    title = (entry.get("title") or "").strip()
    if title:
        parts.append(title)
    summary = (entry.get("summary") or entry.get("description") or "").strip()
    if summary:
        parts.append(summary)
    if transcript.strip():
        parts.append(transcript.strip())
    return "\n\n".join(parts)


def ingest_youtube_channel(channel_id: str, channel_name: str = "") -> Dict[str, int]:
    """Ingest a single YouTube channel RSS feed into raw_posts."""
    url = YOUTUBE_FEED_URL.format(channel_id=channel_id)
    feed = fetch_feed(url)
    if feed is None:
        logger.warning("Skipping YouTube channel %s (%s) — fetch failed.", channel_name or channel_id, url)
        return {"inserted": 0, "skipped": 0, "errors": 0}

    normalized: List[Dict[str, Any]] = []
    for entry in feed.entries:
        vid = extract_video_id(entry)
        transcript = fetch_transcript_text(vid) if vid else ""
        normalized.append(
            {
                "title": (entry.get("title") or "").strip(),
                "link": (entry.get("link") or "").strip(),
                "raw_text": build_youtube_raw_text(entry, transcript=transcript),
                "published_at": _parse_published(entry),
            }
        )

    stats = insert_entries(normalized, source_type="youtube", default_outlet="youtube.com")
    logger.info(
        "YouTube %s — inserted: %d, skipped: %d, errors: %d",
        channel_name or channel_id,
        stats["inserted"],
        stats["skipped"],
        stats["errors"],
    )
    return stats


def load_channels(config_path: str) -> List[Dict[str, str]]:
    """Load YouTube channel definitions from JSON config."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {config_path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Hindi news from YouTube channel RSS.")
    parser.add_argument(
        "--config",
        default=os.path.join("ingestion", "config", "youtube_channels.json"),
        help="Path to JSON file with YouTube channel IDs.",
    )
    args = parser.parse_args()

    channels = load_channels(args.config)
    logger.info("Loaded %d YouTube channel(s) from %s", len(channels), args.config)

    totals = {"inserted": 0, "skipped": 0, "errors": 0}
    for ch in channels:
        stats = ingest_youtube_channel(ch["channel_id"], ch.get("name", ""))
        for k in totals:
            totals[k] += stats[k]

    logger.info(
        "YOUTUBE DONE — inserted: %d, skipped: %d, errors: %d",
        totals["inserted"], totals["skipped"], totals["errors"],
    )


if __name__ == "__main__":
    main()
