# Ingestion Connector & Available Metadata Audit

This document audits all four ingestion connectors in `ingestion/` to catalog available metadata fields, copyright constraints, and gaps addressed by the research dataset collection framework.

---

## 1. Connector Inventory & Available Metadata

| Connector | Source Config | Underlying Protocol | Currently Persisted in `RawPost` | Additional Metadata Available Upstream |
|---|---|---|---|---|
| [`ingestion/news_rss.py`](file:///d:/Projects/ERI/OSINT/ingestion/news_rss.py) | [`feeds.json`](file:///d:/Projects/ERI/OSINT/ingestion/config/feeds.json) (14 news RSS feeds), [`official_blogs.json`](file:///d:/Projects/ERI/OSINT/ingestion/config/official_blogs.json) (2 official feeds: PIB, RBI) | RSS/Atom via `feedparser` | `title`, `summary`/`description`, `link`, `published_parsed`/`updated_parsed`, `source_type` | `entry.id` (`guid`), `entry.author`, `entry.tags` (topic categories), `entry.source.title` & `entry.source.href` (critical for Google News RSS to resolve real publisher instead of `news.google.com`), `feed.feed.title`, `feed.feed.language` |
| [`ingestion/gdelt_api.py`](file:///d:/Projects/ERI/OSINT/ingestion/gdelt_api.py) | Query string (`sourcelang:hin`) | GDELT 2.0 Doc API (`mode=ArtList`, `maxrecords<=250`) | `title`, `url`, `seendate` | `domain` (canonical publisher domain), `language` (`Hindi`), `sourcecountry` (`India`, etc.), `socialimage` (URL reference) |
| [`ingestion/youtube_rss.py`](file:///d:/Projects/ERI/OSINT/ingestion/youtube_rss.py) | [`youtube_channels.json`](file:///d:/Projects/ERI/OSINT/ingestion/config/youtube_channels.json) (3 channels: BBC News Hindi, Aaj Tak, NDTV India) | YouTube Atom XML + `youtube-transcript-api` | `title`, `summary`, `link`, `published_at`, optional captions | `yt_videoid`, `author` (channel name), `channel_id`, transcript language (`hi`/`en`) & auto-generated vs. manual caption metadata |
| [`ingestion/reddit.py`](file:///d:/Projects/ERI/OSINT/ingestion/reddit.py) | [`subreddits.json`](file:///d:/Projects/ERI/OSINT/ingestion/config/subreddits.json) (4 subreddits: `india`, `IndiaSpeaks`, `IndianStockMarket`, `hindi`) | Public Reddit JSON listing (`limit<=100`) | `title`, `selftext`, `permalink`, `created_utc` | `url` (external news link for link posts), `domain`, `subreddit`, `author`, `score`, `num_comments`, `is_self` |

---

## 2. Identified Collection Gaps & Mitigations

1. **Google News RSS Outlet Masking:** `feeds.json` includes a Google News Hindi RSS query (`news.google.com`). Without inspecting `entry.source.title` / `entry.source.href`, all articles resolve to `news.google.com`. The research collector explicitly extracts `entry.source` metadata before falling back to URL host parsing.
2. **GDELT Single-Query `250` Cap:** `gdelt_api.py` caps `maxrecords` at `250` per request. Reaching 500–1,000 articles across 50–100 events requires deterministic multi-query thematic partitioning and non-overlapping `STARTDATETIME`/`ENDDATETIME` slices with deduplication.
3. **Copyright & Full-Text Scraping (`INGEST_FULL_TEXT`):** Commercial Hindi news publishers do not grant blanket full-text redistribution rights. The research dataset framework defaults strictly to `reference_and_snippet` mode (storing URLs, feed titles/RSS summaries, GDELT headlines, timestamps, and outlet provenance without scraping/redistributing copyrighted HTML bodies).
4. **Reddit Access Restrictions:** Per [`docs/prd.md`](file:///d:/Projects/ERI/OSINT/docs/prd.md#L48), Reddit enforces rate limits and API terms; the research collector treats Reddit as opt-in (`--include-reddit`), honors HTTP `403`/`429` immediately without bypassing access controls, and keeps news RSS + GDELT + official feeds as primary sources.
5. **Real vs. Synthetic Isolation:** [`db/demo_seed.py`](file:///d:/Projects/ERI/OSINT/db/demo_seed.py) and `consensus/benchmark_events.json` contain synthetic `.example.com` events. The research collector enforces strict provenance checks rejecting any synthetic or `.example.` domains from `research_dataset/`.
