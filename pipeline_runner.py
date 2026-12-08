"""Automated end-to-end OSINT pipeline orchestrator.

Runs ingestion (RSS, official blogs, GDELT, YouTube), preprocessing,
embedding, clustering, entity extraction, impact classification, and
consensus/quarantine aggregation in sequence.

Usage:
    python -m pipeline_runner --once
    python -m pipeline_runner --interval-minutes 120
"""

import argparse
import logging
import os
import time
from typing import Callable, List, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _safe_step(name: str, fn: Callable[[], None]) -> bool:
    """Execute a pipeline stage, logging any failure without crashing the cycle."""
    logger.info("=== Starting stage: %s ===", name)
    try:
        fn()
        logger.info("=== Completed stage: %s ===", name)
        return True
    except Exception as exc:
        logger.error("Stage '%s' failed: %s", name, exc)
        return False


def run_ingestion_stage() -> None:
    """Run all configured ingestion connectors."""
    from ingestion.gdelt_api import ingest_gdelt
    from ingestion.news_rss import ingest_feed, load_feed_urls
    from ingestion.reddit import ingest_subreddit, load_subreddits
    from ingestion.youtube_rss import ingest_youtube_channel, load_channels

    feeds_path = os.path.join("ingestion", "config", "feeds.json")
    if os.path.exists(feeds_path):
        for url in load_feed_urls(feeds_path):
            ingest_feed(url, source_type="news")

    blogs_path = os.path.join("ingestion", "config", "official_blogs.json")
    if os.path.exists(blogs_path):
        for url in load_feed_urls(blogs_path):
            ingest_feed(url, source_type="official_blog")

    _safe_step("gdelt_api", lambda: ingest_gdelt(timespan="7d", maxrecords=100))

    yt_path = os.path.join("ingestion", "config", "youtube_channels.json")
    if os.path.exists(yt_path):
        for ch in load_channels(yt_path):
            ingest_youtube_channel(ch["channel_id"], ch.get("name", ""))

    reddit_path = os.path.join("ingestion", "config", "subreddits.json")
    if os.path.exists(reddit_path):
        _safe_step(
            "reddit",
            lambda: [
                ingest_subreddit(
                    subreddit=sub["subreddit"],
                    sort=sub.get("sort", "new"),
                    limit=int(sub.get("limit", 25)),
                )
                for sub in load_subreddits(reddit_path)
            ],
        )


def run_once(skip_ml: bool = False) -> List[Tuple[str, bool]]:
    """Run one complete end-to-end pipeline cycle and return stage outcomes."""
    from consensus.aggregate import process_batch as aggregate_consensus
    from preprocessing.clean import process_batch as clean_posts

    results: List[Tuple[str, bool]] = []
    results.append(("ingestion", _safe_step("ingestion", run_ingestion_stage)))
    results.append(("preprocessing", _safe_step("preprocessing", clean_posts)))

    if not skip_ml:
        from clustering.cluster import process_batch as cluster_events
        from clustering.embed import process_batch as embed_posts
        from entities.extract import process_batch as extract_entities
        from impact.classify import process_batch as classify_impact

        results.append(("embed", _safe_step("embed", embed_posts)))
        results.append(("cluster", _safe_step("cluster", cluster_events)))
        results.append(("entities", _safe_step("entities", extract_entities)))
        results.append(("impact", _safe_step("impact", classify_impact)))

    results.append(("consensus", _safe_step("consensus", aggregate_consensus)))
    from alerts.notify import dispatch_alerts

    results.append(("alerts", _safe_step("alerts", dispatch_alerts)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Hindi OSINT pipeline runner.")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one pipeline cycle and exit.",
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=120,
        help="Minutes between automated cycles when running continuously (default: 120).",
    )
    parser.add_argument(
        "--skip-ml",
        action="store_true",
        help="Skip ML stages (embed/cluster/NER/NLI) for fast dry-runs.",
    )
    args = parser.parse_args()

    if args.once:
        run_once(skip_ml=args.skip_ml)
        return

    interval_sec = max(60, args.interval_minutes * 60)
    logger.info("Starting automated worker loop (interval=%d min)...", args.interval_minutes)
    while True:
        run_once(skip_ml=args.skip_ml)
        logger.info("Sleeping %d seconds until next cycle...", interval_sec)
        time.sleep(interval_sec)


if __name__ == "__main__":
    main()
