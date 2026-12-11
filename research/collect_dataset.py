"""Reproducible, copyright-compliant Hindi OSINT research dataset collector.

Collects real Hindi & code-mixed news metadata/snippets from configured RSS feeds,
official blogs, GDELT 2.0 Doc API, YouTube channel RSS, and (optionally) Reddit,
normalizes content, detects exact/near duplicates & syndication clusters, assigns
candidate event IDs under temporal constraints, builds leak-free event-grouped
splits, and generates a dataset statistics & quality-gate report.

Usage:
    python -m research.collect_dataset
    python -m research.collect_dataset --process-only
    python -m research.collect_dataset --gdelt-days 21 --include-youtube
"""

import argparse
import hashlib
import json
import logging
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from langdetect import DetectorFactory, LangDetectException, detect_langs
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from clustering.cluster import get_temporal_window_hours
from ingestion.common import compute_content_hash, normalize_outlet_identity
from ingestion.gdelt_api import fetch_gdelt_articles, parse_gdelt_date
from ingestion.news_rss import _build_raw_text, _parse_published, fetch_feed, load_feed_urls
from ingestion.youtube_rss import (
    YOUTUBE_FEED_URL,
    build_youtube_raw_text,
    extract_video_id,
    fetch_transcript_text,
    load_channels,
)
from preprocessing.clean import clean_text, is_hindi_or_codemixed
from preprocessing.dedup import (
    DEFAULT_HYBRID_THRESHOLD,
    cluster_syndicated_articles,
    compute_minhash,
    is_near_duplicate,
    minhash_similarity,
    split_headline_and_body,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

DATASET_ROOT = Path("research_dataset")
RAW_DIR = DATASET_ROOT / "raw"
PROCESSED_DIR = DATASET_ROOT / "processed"
METADATA_DIR = DATASET_ROOT / "metadata"
ANNOTATIONS_DIR = DATASET_ROOT / "annotations"
GUIDELINES_DIR = DATASET_ROOT / "guidelines"
SPLITS_DIR = DATASET_ROOT / "splits"

RAW_ARTICLES_PATH = RAW_DIR / "raw_articles.jsonl"
PROCESSED_ARTICLES_PATH = PROCESSED_DIR / "processed_articles.jsonl"
CANDIDATE_EVENTS_PATH = PROCESSED_DIR / "candidate_events.jsonl"
SOURCE_REGISTRY_PATH = METADATA_DIR / "source_registry.json"
COLLECTION_MANIFEST_PATH = METADATA_DIR / "collection_manifest.json"
STATS_JSON_PATH = METADATA_DIR / "dataset_statistics_report.json"
STATS_MD_PATH = METADATA_DIR / "dataset_statistics_report.md"

TARGET_MIN_ARTICLES = 500
TARGET_MAX_ARTICLES = 1000
TARGET_MIN_EVENTS = 50
TARGET_MAX_EVENTS = 100

DEFAULT_GDELT_QUERIES = [
    "आरबीआई OR रेपो OR बैंक OR मुद्रास्फीति",
    "निफ्टी OR सेंसेक्स OR शेयर बाजार OR सेबी",
    "रुपया OR डॉलर OR कच्चा तेल OR सोना",
    "किसान OR एमएसपी OR मानसून OR कृषि",
    "बजट OR जीएसटी OR जीडीपी OR उद्योग",
    "रेलवे OR इसरो OR रक्षा OR सुप्रीम कोर्ट",
]

_DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z]{2,}")
_SYNTHETIC_HOST_RE = re.compile(r"(?:^|\.)example\.(?:com|org|net)$", re.IGNORECASE)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_source_registry(path: Path = SOURCE_REGISTRY_PATH) -> Dict[str, Any]:
    if not path.exists():
        return {"default_redistribution_mode": "reference_and_snippet", "sources": {}}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_redistribution_mode(outlet: str, registry: Mapping[str, Any]) -> str:
    sources = registry.get("sources", {})
    if outlet in sources:
        return str(sources[outlet].get("redistribution_mode", "reference_and_snippet"))
    return str(registry.get("default_redistribution_mode", "reference_and_snippet"))


def is_synthetic_record(record: Mapping[str, Any]) -> bool:
    """Reject synthetic or placeholder records from real-world research datasets."""
    if record.get("is_synthetic"):
        return True
    outlet = str(record.get("outlet") or "").strip().lower()
    url = str(record.get("url") or "").strip().lower()
    if _SYNTHETIC_HOST_RE.search(outlet):
        return True
    if ".example." in url or "example.com/" in url:
        return True
    return False


def classify_language_bucket(text: str) -> str:
    """Deterministically categorize text into Hindi, Hindi-English code-mixed, English, or other."""
    if not text or not text.strip():
        return "other"

    has_dev = bool(_DEVANAGARI_CHAR_RE.search(text))
    has_latin = bool(_LATIN_WORD_RE.search(text))

    DetectorFactory.seed = 0
    detected = []
    try:
        detected = [r.lang for r in detect_langs(text)]
    except LangDetectException:
        pass

    if has_dev:
        dev_chars = len(_DEVANAGARI_CHAR_RE.findall(text))
        latin_words = len(_LATIN_WORD_RE.findall(text))
        if has_latin and ("en" in detected or latin_words >= 3 or dev_chars < len(text) * 0.45):
            return "hi_en_codemixed"
        return "hi_devanagari"

    if "en" in detected:
        return "en_only"
    return "other"


def _format_dt_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.replace(microsecond=0).isoformat()


def _parse_dt_iso(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def fetch_rss_records(
    config_path: str,
    source_type: str,
    registry: Mapping[str, Any],
    collected_at: str,
) -> List[Dict[str, Any]]:
    """Fetch RSS/Atom entries preserving feed metadata without full-body scraping."""
    if not os.path.exists(config_path):
        return []
    urls = load_feed_urls(config_path)
    records: List[Dict[str, Any]] = []

    for feed_url in urls:
        feed = fetch_feed(feed_url)
        if feed is None:
            continue
        feed_title = (getattr(feed, "feed", {}) or {}).get("title", "")
        default_outlet = normalize_outlet_identity(feed_url, source_type=source_type)

        for entry in feed.entries:
            title = (entry.get("title") or "").strip()
            link = (entry.get("link") or "").strip()
            raw_text = _build_raw_text(entry)
            if not link or not raw_text:
                continue

            src_meta = entry.get("source") or {}
            explicit_pub = ""
            if isinstance(src_meta, dict):
                explicit_pub = (src_meta.get("href") or src_meta.get("title") or "").strip()

            outlet = normalize_outlet_identity(
                link,
                source_type=source_type,
                default_outlet=default_outlet,
                explicit_outlet=explicit_pub,
            )
            content_hash = compute_content_hash(title, link)
            tags = [
                t.get("term", "").strip()
                for t in (entry.get("tags") or [])
                if isinstance(t, dict) and t.get("term")
            ]

            records.append(
                {
                    "record_id": content_hash,
                    "url": link,
                    "outlet": outlet,
                    "source_connector": "news_rss",
                    "source_type": source_type,
                    "title": title,
                    "raw_text": raw_text,
                    "published_at": _format_dt_iso(_parse_published(entry)),
                    "collected_at": collected_at,
                    "content_hash": content_hash,
                    "redistribution_mode": resolve_redistribution_mode(outlet, registry),
                    "is_synthetic": False,
                    "metadata": {
                        "feed_url": feed_url,
                        "feed_title": feed_title,
                        "guid": (entry.get("id") or "").strip(),
                        "author": (entry.get("author") or "").strip(),
                        "tags": tags,
                        "explicit_publisher": explicit_pub,
                    },
                }
            )
    return records


def fetch_gdelt_records(
    queries: Sequence[str],
    timespan: str,
    maxrecords: int,
    registry: Mapping[str, Any],
    collected_at: str,
) -> List[Dict[str, Any]]:
    """Fetch Hindi news references from GDELT 2.0 Doc API preserving publisher domains."""
    records: List[Dict[str, Any]] = []
    for query in queries:
        articles = fetch_gdelt_articles(query=query, timespan=timespan, maxrecords=maxrecords)
        for art in articles:
            title = (art.get("title") or "").strip()
            url = (art.get("url") or "").strip()
            if not title or not url:
                continue
            domain = (art.get("domain") or "").strip()
            outlet = normalize_outlet_identity(url, source_type="gdelt", explicit_outlet=domain)
            content_hash = compute_content_hash(title, url)
            records.append(
                {
                    "record_id": content_hash,
                    "url": url,
                    "outlet": outlet,
                    "source_connector": "gdelt_api",
                    "source_type": "gdelt",
                    "title": title,
                    "raw_text": title,
                    "published_at": _format_dt_iso(parse_gdelt_date(art.get("seendate"))),
                    "collected_at": collected_at,
                    "content_hash": content_hash,
                    "redistribution_mode": resolve_redistribution_mode(outlet, registry),
                    "is_synthetic": False,
                    "metadata": {
                        "gdelt_query": query,
                        "gdelt_timespan": timespan,
                        "domain": domain,
                        "sourcecountry": (art.get("sourcecountry") or "").strip(),
                        "language_declared": (art.get("language") or "").strip(),
                    },
                }
            )
    return records


def fetch_youtube_records(
    config_path: str,
    registry: Mapping[str, Any],
    collected_at: str,
    include_transcripts: bool = False,
) -> List[Dict[str, Any]]:
    """Fetch YouTube Hindi news channel metadata (and optional captions when enabled)."""
    if not os.path.exists(config_path):
        return []
    channels = load_channels(config_path)
    records: List[Dict[str, Any]] = []

    for ch in channels:
        channel_id = ch["channel_id"]
        channel_name = ch.get("name", "")
        feed = fetch_feed(YOUTUBE_FEED_URL.format(channel_id=channel_id))
        if feed is None:
            continue

        outlet = normalize_outlet_identity(
            channel_name or "youtube.com",
            source_type="youtube",
            default_outlet="youtube.com",
            explicit_outlet=channel_name,
        )
        for entry in feed.entries:
            title = (entry.get("title") or "").strip()
            link = (entry.get("link") or "").strip()
            if not title or not link:
                continue
            vid = extract_video_id(entry)
            transcript = fetch_transcript_text(vid) if (include_transcripts and vid) else ""
            raw_text = build_youtube_raw_text(entry, transcript=transcript)
            content_hash = compute_content_hash(title, link)
            records.append(
                {
                    "record_id": content_hash,
                    "url": link,
                    "outlet": outlet,
                    "source_connector": "youtube_rss",
                    "source_type": "youtube",
                    "title": title,
                    "raw_text": raw_text,
                    "published_at": _format_dt_iso(_parse_published(entry)),
                    "collected_at": collected_at,
                    "content_hash": content_hash,
                    "redistribution_mode": resolve_redistribution_mode(outlet, registry),
                    "is_synthetic": False,
                    "metadata": {
                        "channel_id": channel_id,
                        "channel_name": channel_name,
                        "video_id": vid or "",
                        "has_transcript": bool(transcript),
                    },
                }
            )
    return records


def fetch_reddit_records(
    config_path: str,
    registry: Mapping[str, Any],
    collected_at: str,
) -> List[Dict[str, Any]]:
    """Optional Reddit JSON collector respecting rate limits & access policies."""
    if not os.path.exists(config_path):
        return []
    from ingestion.reddit import fetch_subreddit_posts, load_subreddits, parse_reddit_timestamp

    records: List[Dict[str, Any]] = []
    for sub in load_subreddits(config_path):
        subreddit = sub["subreddit"]
        children = fetch_subreddit_posts(
            subreddit=subreddit,
            sort=sub.get("sort", "new"),
            limit=int(sub.get("limit", 25)),
        )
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
            linked_domain = (data.get("domain") or "").strip()
            outlet = normalize_outlet_identity(
                url,
                source_type="reddit",
                default_outlet="reddit.com",
                explicit_outlet=linked_domain if not linked_domain.startswith("self.") else "reddit.com",
            )
            content_hash = compute_content_hash(title, url)
            records.append(
                {
                    "record_id": content_hash,
                    "url": url,
                    "outlet": outlet,
                    "source_connector": "reddit",
                    "source_type": "reddit",
                    "title": title,
                    "raw_text": raw_text,
                    "published_at": _format_dt_iso(parse_reddit_timestamp(data.get("created_utc"))),
                    "collected_at": collected_at,
                    "content_hash": content_hash,
                    "redistribution_mode": resolve_redistribution_mode(outlet, registry),
                    "is_synthetic": False,
                    "metadata": {
                        "subreddit": subreddit,
                        "linked_url": (data.get("url") or "").strip(),
                        "author": (data.get("author") or "").strip(),
                        "score": data.get("score"),
                        "num_comments": data.get("num_comments"),
                    },
                }
            )
    return records


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def merge_raw_records(
    existing: Sequence[Dict[str, Any]],
    incoming: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Merge incoming real records with existing snapshot deduplicated by content_hash."""
    by_hash: Dict[str, Dict[str, Any]] = {}
    rejected_synthetic = 0
    for rec in list(existing) + list(incoming):
        if is_synthetic_record(rec) or not rec.get("url"):
            rejected_synthetic += 1
            continue
        ch = rec.get("content_hash") or compute_content_hash(
            str(rec.get("title", "")), str(rec.get("url", ""))
        )
        if ch not in by_hash:
            by_hash[ch] = rec

    ordered = sorted(
        by_hash.values(),
        key=lambda r: (r.get("published_at") or "", r.get("collected_at") or "", r["record_id"]),
    )
    return ordered, rejected_synthetic


def assign_candidate_events(
    kept_records: List[Dict[str, Any]],
    sim_threshold: float = 0.28,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Group kept articles into candidate events via TF-IDF cosine + adaptive temporal windows.

    Uses complete-linkage clustering over pairs exceeding `sim_threshold` within the
    adaptive category temporal window (`get_temporal_window_hours`) to prevent
    transitive chaining across unrelated stories.
    """
    if not kept_records:
        return kept_records, []

    texts = [r["cleaned_text"] for r in kept_records]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    tfidf_mat = vec.fit_transform(texts)
    sim_mat = cosine_similarity(tfidf_mat)

    timestamps = [_parse_dt_iso(r.get("published_at")) for r in kept_records]
    windows = [get_temporal_window_hours(t) for t in texts]

    clusters: List[List[int]] = []
    for i in range(len(kept_records)):
        placed_idx: Optional[int] = None
        best_avg_sim = -1.0

        for c_idx, members in enumerate(clusters):
            compatible = True
            sims: List[float] = []
            for j in members:
                sim = float(sim_mat[i, j])
                if sim < sim_threshold:
                    compatible = False
                    break
                if timestamps[i] is not None and timestamps[j] is not None:
                    dt_h = abs((timestamps[i] - timestamps[j]).total_seconds()) / 3600.0
                    max_win = min(windows[i], windows[j])
                    if dt_h > max_win:
                        compatible = False
                        break
                sims.append(sim)

            if compatible:
                avg_sim = sum(sims) / len(sims)
                if avg_sim > best_avg_sim:
                    best_avg_sim = avg_sim
                    placed_idx = c_idx

        if placed_idx is not None:
            clusters[placed_idx].append(i)
        else:
            clusters.append([i])

    # Order events chronologically by earliest timestamp
    def _cluster_sort_key(members: List[int]) -> Tuple[str, str]:
        ts_strs = [kept_records[m]["published_at"] for m in members if kept_records[m].get("published_at")]
        earliest = min(ts_strs) if ts_strs else "9999-12-31T23:59:59"
        return (earliest, kept_records[members[0]]["record_id"])

    clusters.sort(key=_cluster_sort_key)

    events_summary: List[Dict[str, Any]] = []
    for eid, members in enumerate(clusters, start=1):
        outlets = sorted({kept_records[m]["outlet"] for m in members})
        syn_clusters = sorted({kept_records[m]["syndication_cluster_id"] for m in members})
        ts_list = sorted(
            kept_records[m]["published_at"] for m in members if kept_records[m].get("published_at")
        )
        rep_idx = members[0]
        if len(members) > 1:
            sub_sims = sim_mat[np.ix_(members, members)].mean(axis=1)
            rep_idx = members[int(np.argmax(sub_sims))]

        for m in members:
            kept_records[m]["candidate_event_id"] = eid
            kept_records[m]["event_article_count"] = len(members)

        events_summary.append(
            {
                "candidate_event_id": eid,
                "representative_text": kept_records[rep_idx]["cleaned_text"],
                "article_count": len(members),
                "unique_outlets": len(outlets),
                "independent_syndication_clusters": len(syn_clusters),
                "outlets": outlets,
                "earliest_published_at": ts_list[0] if ts_list else None,
                "latest_published_at": ts_list[-1] if ts_list else None,
            }
        )

    return kept_records, events_summary


def build_event_grouped_splits(
    kept_records: Sequence[Dict[str, Any]],
    candidate_events: Sequence[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Create chronological event-grouped train/dev/test (70/15/15) splits without event leakage."""
    if not candidate_events:
        return {"train": [], "dev": [], "test": []}

    ordered_eids = [ev["candidate_event_id"] for ev in candidate_events]
    n_ev = len(ordered_eids)
    n_train = max(1, int(round(0.70 * n_ev))) if n_ev >= 3 else n_ev
    n_dev = max(1, int(round(0.15 * n_ev))) if n_ev >= 3 else 0
    if n_train + n_dev >= n_ev and n_ev >= 3:
        n_train = max(1, n_ev - 2)
        n_dev = 1

    train_eids = set(ordered_eids[:n_train])
    dev_eids = set(ordered_eids[n_train : n_train + n_dev])

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for rec in kept_records:
        eid = rec.get("candidate_event_id")
        if eid in train_eids:
            splits["train"].append(rec)
        elif eid in dev_eids:
            splits["dev"].append(rec)
        else:
            splits["test"].append(rec)
    return splits


def process_collected_corpus(
    raw_records: Sequence[Dict[str, Any]],
    dedup_method: str = "hybrid",
    dedup_threshold: float = DEFAULT_HYBRID_THRESHOLD,
    event_sim_threshold: float = 0.28,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Normalize, language-tag, dedup/syndication-cluster, and event-group raw records."""
    seen_hashes: Set[str] = set()
    kept_texts_by_outlet: Dict[str, List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]]] = defaultdict(list)

    processed: List[Dict[str, Any]] = []
    kept_records: List[Dict[str, Any]] = []

    for rec in raw_records:
        if is_synthetic_record(rec) or not rec.get("url"):
            continue
        cleaned = clean_text(rec.get("raw_text", ""))
        outlet = normalize_outlet_identity(
            str(rec.get("url", "")),
            source_type=str(rec.get("source_type", "")),
            explicit_outlet=str(rec.get("outlet", "")),
        )
        lang_bucket = classify_language_bucket(cleaned)
        cleaned_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest() if cleaned else ""

        status = "kept"
        cur_sig = cur_body_sig = None
        if not cleaned:
            status = "skipped_empty"
        elif cleaned_hash in seen_hashes:
            status = "skipped_exact_duplicate"
        elif not is_hindi_or_codemixed(cleaned):
            status = "skipped_non_hindi"
        else:
            cur_sig = compute_minhash(cleaned)
            _, body_part = split_headline_and_body(cleaned)
            cur_body_sig = compute_minhash(body_part or cleaned)
            for prev_txt, prev_sig, prev_body_sig in kept_texts_by_outlet[outlet]:
                if (
                    minhash_similarity(cur_sig, prev_sig) >= 0.08
                    or minhash_similarity(cur_body_sig, prev_body_sig) >= 0.08
                ) and is_near_duplicate(cleaned, prev_txt, method=dedup_method, threshold=dedup_threshold):
                    status = "skipped_same_outlet_near_duplicate"
                    break

        entry = {
            "record_id": rec["record_id"],
            "url": rec["url"],
            "outlet": outlet,
            "source_connector": rec.get("source_connector", "unknown"),
            "source_type": rec.get("source_type", "unknown"),
            "title": rec.get("title", ""),
            "cleaned_text": cleaned,
            "cleaned_text_hash": cleaned_hash,
            "language_bucket": lang_bucket,
            "status": status,
            "published_at": rec.get("published_at"),
            "collected_at": rec.get("collected_at"),
            "redistribution_mode": rec.get("redistribution_mode", "reference_and_snippet"),
            "syndication_cluster_id": None,
            "syndication_cluster_size": 1,
            "candidate_event_id": None,
            "event_article_count": 0,
            "metadata": rec.get("metadata", {}),
        }
        processed.append(entry)

        if status == "kept":
            seen_hashes.add(cleaned_hash)
            assert cur_sig is not None and cur_body_sig is not None
            kept_texts_by_outlet[outlet].append((cleaned, cur_sig, cur_body_sig))
            kept_records.append(entry)

    # Cross-outlet syndication clustering (keeps articles while tagging cluster IDs)
    if kept_records:
        syn_clusters = cluster_syndicated_articles(
            [r["cleaned_text"] for r in kept_records],
            method=dedup_method,
            threshold=dedup_threshold,
            body_guard=True,
        )
        for cid, members in enumerate(syn_clusters, start=1):
            for idx in members:
                kept_records[idx]["syndication_cluster_id"] = cid
                kept_records[idx]["syndication_cluster_size"] = len(members)

    # Candidate event association under temporal constraints
    kept_records, candidate_events = assign_candidate_events(
        kept_records, sim_threshold=event_sim_threshold
    )

    stats = compute_dataset_statistics(processed, kept_records, candidate_events)
    return processed, candidate_events, stats


def compute_dataset_statistics(
    processed: Sequence[Dict[str, Any]],
    kept_records: Sequence[Dict[str, Any]],
    candidate_events: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute outlet, event, language, duplication, temporal stats, and quality gates."""
    status_counts = Counter(r["status"] for r in processed)
    lang_counts = Counter(r["language_bucket"] for r in processed)
    kept_lang_counts = Counter(r["language_bucket"] for r in kept_records)
    outlet_counts = Counter(r["outlet"] for r in kept_records)
    connector_counts = Counter(r["source_connector"] for r in kept_records)

    syndicated_articles = sum(1 for r in kept_records if r.get("syndication_cluster_size", 1) > 1)
    syndicated_clusters = len(
        {r["syndication_cluster_id"] for r in kept_records if r.get("syndication_cluster_size", 1) > 1}
    )

    multi_article_events = [e for e in candidate_events if e["article_count"] >= 2]
    multi_outlet_events = [e for e in candidate_events if e["unique_outlets"] >= 2]

    pub_dates = sorted(r["published_at"] for r in kept_records if r.get("published_at"))
    daily_counts = Counter(ts[:10] for ts in pub_dates)

    # Provenance & target quality gates
    provenance_valid = all(
        bool(r.get("url"))
        and bool(r.get("outlet"))
        and bool(r.get("source_connector"))
        and bool(r.get("collected_at"))
        and bool(r.get("redistribution_mode"))
        for r in kept_records
    ) if kept_records else False

    ts_coverage = (len(pub_dates) / len(kept_records)) if kept_records else 0.0
    article_target_met = TARGET_MIN_ARTICLES <= len(kept_records) <= TARGET_MAX_ARTICLES
    event_target_met = TARGET_MIN_EVENTS <= len(multi_article_events) <= TARGET_MAX_EVENTS
    all_gates_passed = bool(
        kept_records
        and provenance_valid
        and ts_coverage >= 0.85
        and article_target_met
        and event_target_met
    )

    return {
        "generated_at": utc_now_iso(),
        "quality_gates": {
            "overall_status": "COMPLETE" if all_gates_passed else "INCOMPLETE",
            "target_articles_range": [TARGET_MIN_ARTICLES, TARGET_MAX_ARTICLES],
            "actual_kept_articles": len(kept_records),
            "article_target_met": article_target_met,
            "target_multi_article_events_range": [TARGET_MIN_EVENTS, TARGET_MAX_EVENTS],
            "actual_total_candidate_events": len(candidate_events),
            "actual_multi_article_events": len(multi_article_events),
            "actual_multi_outlet_events": len(multi_outlet_events),
            "event_target_met": event_target_met,
            "provenance_complete": provenance_valid,
            "timestamp_coverage": round(ts_coverage, 4),
        },
        "corpus_totals": {
            "raw_processed_records": len(processed),
            "kept_hindi_and_codemixed": len(kept_records),
            "status_breakdown": dict(status_counts),
        },
        "outlet_distribution": dict(outlet_counts.most_common()),
        "connector_distribution": dict(connector_counts.most_common()),
        "language_distribution": {
            "all_processed": dict(lang_counts),
            "kept_only": dict(kept_lang_counts),
        },
        "duplication_and_syndication": {
            "exact_duplicates_skipped": status_counts.get("skipped_exact_duplicate", 0),
            "same_outlet_near_dups_skipped": status_counts.get("skipped_same_outlet_near_duplicate", 0),
            "cross_outlet_syndicated_articles_kept": syndicated_articles,
            "cross_outlet_syndication_clusters": syndicated_clusters,
        },
        "event_distribution": {
            "total_candidate_events": len(candidate_events),
            "multi_article_events": len(multi_article_events),
            "multi_outlet_events": len(multi_outlet_events),
            "singleton_events": len(candidate_events) - len(multi_article_events),
            "max_event_size": max((e["article_count"] for e in candidate_events), default=0),
        },
        "temporal_coverage": {
            "earliest_published_at": pub_dates[0] if pub_dates else None,
            "latest_published_at": pub_dates[-1] if pub_dates else None,
            "articles_with_timestamp": len(pub_dates),
            "articles_missing_timestamp": len(kept_records) - len(pub_dates),
            "daily_article_counts": dict(sorted(daily_counts.items())),
        },
    }


def render_statistics_markdown(stats: Mapping[str, Any]) -> str:
    gates = stats["quality_gates"]
    totals = stats["corpus_totals"]
    dup = stats["duplication_and_syndication"]
    ev = stats["event_distribution"]
    temp = stats["temporal_coverage"]

    lines = [
        "# Research Dataset Statistics Report",
        "",
        f"**Generated At:** `{stats['generated_at']}`  ",
        f"**Collection Status:** **`{gates['overall_status']}`**",
        "",
        "## 1. Quality Gates & Target Progress",
        "",
        "| Check | Target | Observed | Passed |",
        "|---|---|---|---|",
        f"| Kept Hindi / Code-Mixed Articles | `{TARGET_MIN_ARTICLES}–{TARGET_MAX_ARTICLES}` | `{gates['actual_kept_articles']}` | `{gates['article_target_met']}` |",
        f"| Multi-Article Candidate Events | `{TARGET_MIN_EVENTS}–{TARGET_MAX_EVENTS}` | `{gates['actual_multi_article_events']}` (total: `{gates['actual_total_candidate_events']}`) | `{gates['event_target_met']}` |",
        f"| Provenance Fields Complete | `True` | `{gates['provenance_complete']}` | `{gates['provenance_complete']}` |",
        f"| Timestamp Coverage | `>= 0.85` | `{gates['timestamp_coverage']}` | `{gates['timestamp_coverage'] >= 0.85}` |",
        "",
        "## 2. Corpus & Duplication Breakdown",
        f"- Total raw records evaluated: `{totals['raw_processed_records']}`",
        f"- Kept Hindi & code-mixed articles: `{totals['kept_hindi_and_codemixed']}`",
        f"- Exact duplicates skipped: `{dup['exact_duplicates_skipped']}`",
        f"- Same-outlet near-duplicates skipped: `{dup['same_outlet_near_dups_skipped']}`",
        f"- Cross-outlet syndicated articles preserved: `{dup['cross_outlet_syndicated_articles_kept']}` across `{dup['cross_outlet_syndication_clusters']}` clusters",
        "",
        "## 3. Language Distribution (Kept Corpus)",
        f"- `{json.dumps(stats['language_distribution']['kept_only'], ensure_ascii=False)}`",
        "",
        "## 4. Candidate Event Distribution",
        f"- Total candidate events: `{ev['total_candidate_events']}` (multi-article: `{ev['multi_article_events']}`, multi-outlet: `{ev['multi_outlet_events']}`, singletons: `{ev['singleton_events']}`, max size: `{ev['max_event_size']}`)",
        "",
        "## 5. Temporal Coverage",
        f"- Range: `{temp['earliest_published_at']}` -> `{temp['latest_published_at']}`",
        f"- With timestamp: `{temp['articles_with_timestamp']}`, missing: `{temp['articles_missing_timestamp']}`",
        "",
        "## 6. Outlet & Connector Distribution (Kept Corpus)",
        f"- Connectors: `{json.dumps(stats['connector_distribution'], ensure_ascii=False)}`",
        f"- Outlets: `{json.dumps(stats['outlet_distribution'], ensure_ascii=False)}`",
        "",
    ]
    return "\n".join(lines)


def run_collection_pipeline(
    process_only: bool = False,
    gdelt_timespan: str = "14d",
    gdelt_maxrecords: int = 150,
    include_youtube: bool = False,
    include_youtube_transcripts: bool = False,
    include_reddit: bool = False,
) -> Dict[str, Any]:
    """Execute end-to-end collection (optional), processing, splitting, and reporting."""
    registry = load_source_registry()
    collected_at = utc_now_iso()
    existing_raw = load_jsonl(RAW_ARTICLES_PATH)
    incoming: List[Dict[str, Any]] = []

    if not process_only:
        incoming.extend(
            fetch_rss_records(
                os.path.join("ingestion", "config", "feeds.json"),
                source_type="news",
                registry=registry,
                collected_at=collected_at,
            )
        )
        incoming.extend(
            fetch_rss_records(
                os.path.join("ingestion", "config", "official_blogs.json"),
                source_type="official_blog",
                registry=registry,
                collected_at=collected_at,
            )
        )
        incoming.extend(
            fetch_gdelt_records(
                queries=DEFAULT_GDELT_QUERIES,
                timespan=gdelt_timespan,
                maxrecords=gdelt_maxrecords,
                registry=registry,
                collected_at=collected_at,
            )
        )
        if include_youtube:
            incoming.extend(
                fetch_youtube_records(
                    os.path.join("ingestion", "config", "youtube_channels.json"),
                    registry=registry,
                    collected_at=collected_at,
                    include_transcripts=include_youtube_transcripts,
                )
            )
        if include_reddit:
            incoming.extend(
                fetch_reddit_records(
                    os.path.join("ingestion", "config", "subreddits.json"),
                    registry=registry,
                    collected_at=collected_at,
                )
            )

    merged_raw, rejected_synthetic = merge_raw_records(existing_raw, incoming)
    write_jsonl(RAW_ARTICLES_PATH, merged_raw)

    processed, candidate_events, stats = process_collected_corpus(merged_raw)
    kept_records = [r for r in processed if r["status"] == "kept"]
    write_jsonl(PROCESSED_ARTICLES_PATH, processed)
    write_jsonl(CANDIDATE_EVENTS_PATH, candidate_events)

    splits = build_event_grouped_splits(kept_records, candidate_events)
    for split_name, split_rows in splits.items():
        write_jsonl(SPLITS_DIR / f"{split_name}.jsonl", split_rows)

    manifest = {
        "manifest_version": "1.0",
        "collected_at": collected_at,
        "process_only": process_only,
        "gdelt_timespan": gdelt_timespan,
        "gdelt_maxrecords": gdelt_maxrecords,
        "include_youtube": include_youtube,
        "include_reddit": include_reddit,
        "rejected_synthetic_or_invalid": rejected_synthetic,
        "raw_total_records": len(merged_raw),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "quality_gates": stats["quality_gates"],
    }
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(COLLECTION_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(STATS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    with open(STATS_MD_PATH, "w", encoding="utf-8") as f:
        f.write(render_statistics_markdown(stats))

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect & process Hindi OSINT research dataset.")
    parser.add_argument("--process-only", action="store_true", help="Reprocess existing raw_articles.jsonl offline.")
    parser.add_argument("--gdelt-timespan", default="14d")
    parser.add_argument("--gdelt-maxrecords", type=int, default=150)
    parser.add_argument("--include-youtube", action="store_true")
    parser.add_argument("--include-youtube-transcripts", action="store_true")
    parser.add_argument("--include-reddit", action="store_true")
    args = parser.parse_args()

    stats = run_collection_pipeline(
        process_only=args.process_only,
        gdelt_timespan=args.gdelt_timespan,
        gdelt_maxrecords=args.gdelt_maxrecords,
        include_youtube=args.include_youtube,
        include_youtube_transcripts=args.include_youtube_transcripts,
        include_reddit=args.include_reddit,
    )
    print(json.dumps(stats["quality_gates"], indent=2))


if __name__ == "__main__":
    main()
