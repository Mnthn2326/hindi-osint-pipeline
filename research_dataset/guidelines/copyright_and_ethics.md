# Copyright, Access Compliance & Data Governance Guidelines

1. **Publisher Copyright & Redistribution Policy:**
   - Commercial news articles are copyrighted works. Unless an explicit open license applies, `research_dataset/` operates in **`reference_and_snippet`** mode:
     - Store canonical article URL, publication timestamp, normalized outlet identity, source connector provenance, feed/API headline and RSS summary snippet (or GDELT metadata title), and SHA-256 content hashes.
     - Do **not** scrape or redistribute full commercial article bodies. Researchers replicating full-text NLI experiments locally must re-hydrate permitted URLs from their own lawful access or evaluate on snippet/title metadata.
2. **Access Control & Rate Limiting:**
   - Honor HTTP `403`, `429`, `451`, paywalls, and `robots.txt` exclusions. Never spoof headers, rotate proxies, or bypass anti-bot/CAPTCHA controls.
   - Use an explicit research User-Agent (`HindiOSINTResearchCollector/1.0`) and inter-request delays (`>= 1.0s` between calls to the same host).
   - Reddit ingestion is disabled by default and only used where legally accessible under public endpoint limits.
3. **Real vs. Synthetic Dataset Separation:**
   - `research_dataset/` is strictly reserved for **real-world collected observations**.
   - Synthetic test suites (`consensus/benchmark_events.json`, `db/demo_seed.py`, `research/datasets/*.json`) must never be mixed into `research_dataset/`. The collection pipeline rejects `.example.com`, `.example`, and `synthetic` provenance flags.
4. **Provenance Requirements:**
   - Every record in `research_dataset/raw/` and `research_dataset/processed/` must carry `record_id`, `url`, `outlet`, `source_connector`, `published_at` (or `null` explicitly tracked), `collected_at`, `redistribution_mode`, and `content_hash`.
