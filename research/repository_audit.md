# Repository Audit: Hindi OSINT Entity Impact Pipeline

**Audit Scope:** Complete static and runtime inspection of `https://github.com/Mnthn2326/hindi-osint-pipeline` (local workspace at `main`, head commit `5853079`).  
**Constraint:** Read-only audit; no existing source files were modified.

---

## 1. Executive Summary

The repository implements an end-to-end prototype for Hindi Open Source Intelligence (OSINT) event detection, entity-level impact classification, multi-source consensus aggregation (**Sacred Consensus**), outlet trust scoring/quarantine, alerting, and analyst visualization.

While the engineering scaffold is cohesive and includes 58 passing model-free unit tests plus a 12-event synthetic ablation script, the system is currently an **engineering MVP rather than a scientifically validated research system**. Key blockers to academic publication include:
1. Absence of an annotated real-world Hindi multi-source evaluation corpus.
2. Heuristic formulation of Sacred Consensus and EMA trust without correlation/syndication awareness, uncertainty quantification, recovery dynamics, or time-decay.
3. Cross-stage schema and data-flow bugs (notably non-unique `raw_posts.source_id` joins, circular trust updates during contested events, one-way quarantine deadlocks, and unused database embedding columns).
4. Reproducibility gaps (unpinned HuggingFace model revisions, nondeterministic `langdetect`, committed binary `.npz` cache of unknown provenance, and inconsistent event timestamp sorting across modules).

---

## 2. Existing Architecture

The codebase evolved beyond its original 7-table, RSS-only MVP specification ([`docs/architecture.md`](file:///d:/Projects/ERI/OSINT/docs/architecture.md), [`docs/prd.md`](file:///d:/Projects/ERI/OSINT/docs/prd.md)) into a multi-connector platform with 9 database tables, alerting, API authentication, and automated scheduling.

### 2.1 Component Map

| Layer | Module(s) | Responsibility |
|---|---|---|
| **Orchestration** | [`pipeline_runner.py`](file:///d:/Projects/ERI/OSINT/pipeline_runner.py) | Sequential batch runner (`--once`, `--interval-minutes`, `--skip-ml`) with per-stage `_safe_step` isolation |
| **Ingestion** | [`ingestion/common.py`](file:///d:/Projects/ERI/OSINT/ingestion/common.py), [`news_rss.py`](file:///d:/Projects/ERI/OSINT/ingestion/news_rss.py), [`gdelt_api.py`](file:///d:/Projects/ERI/OSINT/ingestion/gdelt_api.py), [`youtube_rss.py`](file:///d:/Projects/ERI/OSINT/ingestion/youtube_rss.py), [`reddit.py`](file:///d:/Projects/ERI/OSINT/ingestion/reddit.py) | Fetches RSS (14 news feeds + 2 official blogs), GDELT 2.0 (`sourcelang:hin`), YouTube channel RSS + transcripts, and Reddit JSON; optional full-article HTML scraping (`INGEST_FULL_TEXT`) |
| **Preprocessing** | [`preprocessing/clean.py`](file:///d:/Projects/ERI/OSINT/preprocessing/clean.py) | HTML stripping, whitespace normalization, SHA-256 exact text deduplication, `langdetect` + Devanagari script filtering |
| **Event Detection** | [`clustering/embed.py`](file:///d:/Projects/ERI/OSINT/clustering/embed.py), [`clustering/cluster.py`](file:///d:/Projects/ERI/OSINT/clustering/cluster.py) | `l3cube-pune/hindi-sentence-bert-nli` embeddings; incremental centroid matching + UMAP + HDBSCAN clustering |
| **Entity Extraction** | [`entities/extract.py`](file:///d:/Projects/ERI/OSINT/entities/extract.py), [`entities/entity_dict.json`](file:///d:/Projects/ERI/OSINT/entities/entity_dict.json) | Token-classification NER (`ai4bharat/IndicNER` with fallback `mirfan899/hindi-roberta-ner`) + curated dictionary alias resolution (~150+ entities) |
| **Impact NLI** | [`impact/classify.py`](file:///d:/Projects/ERI/OSINT/impact/classify.py), [`impact/evidence.py`](file:///d:/Projects/ERI/OSINT/impact/evidence.py) | Zero-shot NLI (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) per `(event, entity, post)` + heuristic sentence evidence extractor |
| **Consensus & Trust** | [`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py) | Sacred Consensus, normalized Shannon entropy disagreement, EMA source trust, drift, and Situation Criticality Index |
| **Alerting** | [`alerts/notify.py`](file:///d:/Projects/ERI/OSINT/alerts/notify.py) | Evaluates `ESCALATING` entities and `blocked` outlets; dispatches via Slack/webhook or SMTP |
| **Storage** | [`db/models.py`](file:///d:/Projects/ERI/OSINT/db/models.py), [`db/migrations/`](file:///d:/Projects/ERI/OSINT/db/migrations/versions/) | PostgreSQL 15 via SQLAlchemy 2.0 & Alembic (9 tables across 6 migrations) |
| **Serving & UI** | [`api/main.py`](file:///d:/Projects/ERI/OSINT/api/main.py), [`dashboard/app.py`](file:///d:/Projects/ERI/OSINT/dashboard/app.py) | FastAPI REST API (read/write, API key auth, rate limiting, Prometheus `/metrics`, background runs) + 4-tab Streamlit dashboard |
| **Deployment & CI** | [`Dockerfile`](file:///d:/Projects/ERI/OSINT/Dockerfile), [`docker-compose.yml`](file:///d:/Projects/ERI/OSINT/docker-compose.yml), [`.github/workflows/ci.yml`](file:///d:/Projects/ERI/OSINT/.github/workflows/ci.yml) | Multi-stage Docker (`api`, `dashboard`, `worker`, `postgres`) + GitHub Actions running `py_compile`, `unittest`, and `evaluate_ablation` |

### 2.2 Documentation vs. Implementation Drift

Several `docs/*.md` contracts no longer reflect the actual codebase:
- [`docs/architecture.md`](file:///d:/Projects/ERI/OSINT/docs/architecture.md#L72-L83) lists 7 tables and a read-only API; [`db/models.py`](file:///d:/Projects/ERI/OSINT/db/models.py#L216-L240) defines **9 tables** (adding `source_profiles` and `pipeline_runs`) plus `cleaned_text_hash` and `embedding` columns on `raw_posts`.
- [`docs/prd.md`](file:///d:/Projects/ERI/OSINT/docs/prd.md#L47-L56) and [`docs/rules.md`](file:///d:/Projects/ERI/OSINT/docs/rules.md#L43-L58) mark Reddit, YouTube, incremental clustering, scheduled jobs, and API auth as explicitly out of scope, whereas all five are implemented in the repository.
- [`entities/extract.py`](file:///d:/Projects/ERI/OSINT/entities/extract.py#L4) docstring references `mirfan899/hindi-roberta-ner`, while the runtime default is `ai4bharat/IndicNER`.

---

## 3. Current Data Flow & State Mutations

```text
[RSS / Blogs / GDELT / YouTube / Reddit]
   │  compute_content_hash(title|link) -> dedup against raw_posts.content_hash
   │  check source_profiles.status == 'blocked' -> status='quarantined' else 'pending'
   ▼
raw_posts (status='pending' | 'quarantined')
   │  [preprocessing/clean.py] reads status='pending'
   │  strips HTML -> SHA-256 cleaned_text_hash dedup -> langdetect/Devanagari filter
   ▼
raw_posts (status='kept' | 'skipped_empty' | 'skipped_duplicate' | 'skipped_non_hindi')
   │  [clustering/embed.py] reads status='kept'
   │  writes RawPost.embedding (Postgres ARRAY(Float)) AND clustering/embeddings.npz
   ▼
clustering/embeddings.npz (post_ids, embeddings)
   │  [clustering/cluster.py] reads ONLY embeddings.npz (ignores RawPost.embedding)
   │  Incremental: cosine_sim >= 0.78 -> existing centroids; leftover -> UMAP + HDBSCAN
   ▼
events, event_post_map
   │  [entities/extract.py] WIPES event_entity_consensus, event_entity_impact, event_entities
   │  syncs entities/entity_dict.json -> entities; NER on unique event texts -> alias match
   ▼
entities, event_entities, entities/discovered_candidates.json
   │  [impact/classify.py] WIPES event_entity_consensus, event_entity_impact
   │  runs zero-shot NLI on (event, entity, linked_post) deduped by post.source_id
   ▼
event_entity_impact
   │  [consensus/aggregate.py] WIPES event_entity_consensus, source_profiles
   │  outer-joins EventEntityImpact to RawPost on source_id -> sorts chronologically
   │  computes Sacred Consensus + updates EMA trust -> persists EventEntityConsensus & SourceProfile
   ▼
event_entity_consensus, source_profiles
   │  [alerts/notify.py], [api/main.py], [dashboard/app.py]
   │  recomputes Sacred/Raw timelines, drift, criticality, evidence sentences on read
```

---

## 4. Existing Evaluation Scripts & Test Suite

Running the repository's existing checks in this environment produced:
- `python -m unittest discover -s . -p "test_*.py"`: **58 tests ran in 0.307s, OK**.
- `python -m consensus.evaluate_ablation`: **Exited with code 0** on 12 synthetic events (`baseline_accuracy=0.75`, `baseline_macro_f1=0.5985`, `baseline_mean_distortion=0.4839`; `sacred_accuracy=1.0`, `sacred_macro_f1=1.0`, `sacred_mean_distortion=0.1553`).

| Script | What It Actually Tests | Scientific Validity Assessment |
|---|---|---|
| [`consensus/evaluate_ablation.py`](file:///d:/Projects/ERI/OSINT/consensus/evaluate_ablation.py) & [`benchmark_events.json`](file:///d:/Projects/ERI/OSINT/consensus/benchmark_events.json) | 12 hand-crafted events with 4 credible outlets + 1 persistently wrong synthetic outlet (`clickbait-spin.example.com`) | **Insufficient for publication.** Small N=12, synthetic labels, trivial adversary (100% wrong with 0.92–0.99 conf), no noise/correlation/cold-start/recovery scenarios, no statistical CIs, no literature baselines beyond unweighted majority vote. |
| [`impact/pilot_test.py`](file:///d:/Projects/ERI/OSINT/impact/pilot_test.py) | 5 hand-picked Hindi headline + entity pairs for zero-shot NLI | **Smoke gate only.** Not automated in CI, no confusion matrix, uses headlines only rather than full articles. |
| [`clustering/verify_embeddings.py`](file:///d:/Projects/ERI/OSINT/clustering/verify_embeddings.py) | Cosine similarity check on hardcoded `post_id`s `2, 4, 6` from `embeddings.npz` | **Ad-hoc local script.** Tied to specific historical DB IDs. |
| [`db/demo_seed.py`](file:///d:/Projects/ERI/OSINT/db/demo_seed.py) | Seeds 6 multi-day synthetic Hindi events with pre-assigned oracle impact labels | **Demo fallback only.** Cannot validate NER, clustering, or NLI. |
| Unit tests (`test_*.py`, 10 files) | Pure helper logic, mocked API handlers (`_FakeDB`), mocked HTTP connectors | **Good unit hygiene**, but zero end-to-end integration tests against Postgres or ML models. |

---

## 5. Technical Debt & Engineering Bugs

1. **Row Fan-Out on `source_id` Join (`EventEntityImpact.source_id == RawPost.source_id`)**:
   - `RawPost.source_id` is **not unique** in [`db/models.py`](file:///d:/Projects/ERI/OSINT/db/models.py#L74) (only `content_hash = sha256(title|link)` is unique). If an RSS or GDELT feed updates an article title at the same URL, `raw_posts` stores two rows with the same `source_id`.
   - [`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L248-L252), [`alerts/notify.py`](file:///d:/Projects/ERI/OSINT/alerts/notify.py#L121-L126), and [`api/main.py`](file:///d:/Projects/ERI/OSINT/api/main.py#L366-L371) all join on `EventEntityImpact.source_id == RawPost.source_id`, which silently duplicates impact votes and corrupts consensus counts and trust updates.
2. **Inconsistent Event Timestamp Ordering Across Modules**:
   - `consensus/aggregate.py` ([L272-L275](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L272-L275)) falls back to `datetime.min` when `RawPost.published_at` is `None`.
   - `api/main.py` ([L573](file:///d:/Projects/ERI/OSINT/api/main.py#L573)) and `alerts/notify.py` ([L131](file:///d:/Projects/ERI/OSINT/alerts/notify.py#L131)) fall back to `Event.created_at`.
   - Thus, the chronological ordering used to compute trust in `aggregate.py` can differ from the timeline rendered in `/entities/{id}/drift`.
3. **Manual Source Overrides Are Silently Wiped**:
   - `POST /sources/{outlet}/status` ([`api/main.py`](file:///d:/Projects/ERI/OSINT/api/main.py#L677-L711)) mutates `SourceProfile.status` in Postgres, but `consensus/aggregate.py` ([L239-L240](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L239-L240)) executes `session.query(SourceProfile).delete()` on every batch run, erasing analyst overrides.
4. **Split Brain Between `.npz` File and Postgres `raw_posts.embedding`**:
   - [`clustering/embed.py`](file:///d:/Projects/ERI/OSINT/clustering/embed.py#L138-L144) writes embeddings to both `RawPost.embedding` and `clustering/embeddings.npz`, while [`clustering/cluster.py`](file:///d:/Projects/ERI/OSINT/clustering/cluster.py#L159-L161) only loads `clustering/embeddings.npz` and matches solely by `post_id` (without verifying `cleaned_text_hash`). Re-seeding or resetting the DB without deleting `embeddings.npz` causes silent embedding/post mismatches.
5. **Quarantine Deadlock at Ingestion**:
   - [`ingestion/common.py`](file:///d:/Projects/ERI/OSINT/ingestion/common.py#L151-L153) marks incoming posts from `blocked` outlets as `status="quarantined"`. Because `clean.py` only queries `status == "pending"`, blocked outlets never enter clustering, NLI, or consensus again—preventing evaluation of recovery or false-positive quarantine reversal.
6. **DB Session Leaks on Early Returns**:
   - [`entities/extract.py`](file:///d:/Projects/ERI/OSINT/entities/extract.py#L171-L173) and [`impact/classify.py`](file:///d:/Projects/ERI/OSINT/impact/classify.py#L84-L86) return early when `events` or `pairs` is empty *before* entering `try/finally`, leaking open SQLAlchemy sessions.
7. **Mutable In-Memory State in Multi-Worker API & Rate Limiter**:
   - `_pipeline_state` and `_rate_buckets` in [`api/main.py`](file:///d:/Projects/ERI/OSINT/api/main.py#L74-L93) are process-local; `GET /pipeline/status` does not read from `PipelineRun` in Postgres.
8. **Silent `impact/classify.py` Unused Variable & Truncation**:
   - `compute_continuous_sentiment()` is called in [`impact/classify.py`](file:///d:/Projects/ERI/OSINT/impact/classify.py#L136) and discarded (`_intensity`); only discrete argmax label and top probability are persisted. Full articles (up to 4,000 chars) are passed directly to `mDeBERTa` without chunking or entity-windowing, silently truncating beyond 512 tokens.
9. **Sequential DB Queries Inside Loops**:
   - `preprocessing/clean.py` queries `RawPost.post_id` per post; `entities/extract.py` queries `RawPost.cleaned_text` per event; `impact/classify.py` queries `Entity` per `(event, entity)` pair.
10. **Duplicate Business Logic Across Serving Layers**:
    - Timeline reconstruction and Sacred Consensus re-scoring are duplicated across [`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py), [`api/main.py`](file:///d:/Projects/ERI/OSINT/api/main.py#L540-L674), and [`alerts/notify.py`](file:///d:/Projects/ERI/OSINT/alerts/notify.py#L106-L195).

---

## 6. Potential Data Leakage & Evaluation Bias

1. **Threshold Tuning on the Benchmark Dataset**:
   - Commit `2cb8f45` (`feat(day-6): add ablation benchmark, refine trust penalty, and verify quarantine`) introduced `benchmark_events.json` simultaneously with tuning `TRUST_AUTH_THRESHOLD`, `TRUST_BLOCK_THRESHOLD`, `EMA_ALPHA`, and `BRANCH_DEVIATION_THRESHOLD`. Using the same 12-event synthetic file for both hyperparameter calibration and reporting (`100%` accuracy / `1.0` Macro-F1) constitutes direct evaluation overfitting.
2. **Metric / Label Asymmetry Between Baseline and Proposed Method**:
   - In [`consensus/evaluate_ablation.py`](file:///d:/Projects/ERI/OSINT/consensus/evaluate_ablation.py#L72-L83), `compute_consensus()` (baseline) can never emit `"mixed"`, whereas Event 12 in `benchmark_events.json` has `"ground_truth_consensus": "mixed"`. Thus, even a perfect unweighted baseline is structurally capped below `1.0` accuracy (`<= 11/12 = 0.9167`) while Sacred Consensus has an exclusive `"mixed"` rule.
3. **Confirmation Bias / Circular Self-Reinforcement**:
   - Because there is no external ground truth at runtime, `Sacred Consensus` updates outlet trust based on agreement with `sacred_score`—which is itself computed from those outlets' trust weights. If an error or coordinated spin dominates an early event, the trust update reinforces the wrong consensus and penalizes truthful dissenters (positive feedback loop).
4. **Chronological Leakage in Batch Replay**:
   - `consensus/aggregate.py` re-sorts all historical `(event_id, entity_id)` pairs by `min(published_at)` across all posts in an event. Using the minimum timestamp of an event or replaying full batches without strict causal event-time cutoffs can leak future corrections or cross-entity updates within the same event timestamp.
5. **Pre-committed `clustering/embeddings.npz`**:
   - An 898 KB binary `clustering/embeddings.npz` is tracked in git; its generating corpus, dates, and DB state are undocumented.

---

## 7. Reproducibility Problems

1. **Nondeterministic Language Identification**:
   - `preprocessing/clean.py` calls `langdetect.detect_langs()` without setting `langdetect.DetectorFactory.seed = 0`. `langdetect` is explicitly stochastic due to n-gram sampling, producing non-reproducible filtering on short or code-mixed Hindi/English posts.
2. **Unpinned Model Revisions**:
   - `l3cube-pune/hindi-sentence-bert-nli`, `ai4bharat/IndicNER`, `mirfan899/hindi-roberta-ner`, and `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` are loaded by repository ID only, without HuggingFace commit hashes (`revision=...`). Upstream model updates silently alter results.
3. **Under-specified Dependency Pins**:
   - [`requirements.txt`](file:///d:/Projects/ERI/OSINT/requirements.txt#L9) leaves `youtube-transcript-api>=0.6.2` unpinned, violating [`docs/tech_stack.md`](file:///d:/Projects/ERI/OSINT/docs/tech_stack.md#L73-L77).
4. **Stochastic / Order-Dependent Clustering**:
   - `hdbscan.HDBSCAN` has no seed parameter; `UMAP(random_state=42)` is sensitive to input ordering and BLAS/numba threading. Incremental centroid assignment (`cluster.py`) depends on batch arrival order (`assigned` posts update centroids only on rebuild, not incrementally—or rather `event_centroids` includes all existing links, so batch boundaries change which posts become seeds for new events vs attach to old ones).
5. **Non-deterministic Iteration Over `set` / Dict Ordering in Downstream Aggregations**:
   - In `entities/extract.py` ([L214-L225](file:///d:/Projects/ERI/OSINT/entities/extract.py#L214-L225)), `resolve_entity` iterates over `alias_map.items()` in step 3 without sorting longest-first (unlike step 2 `compile_alias_matcher`), making substring fallback sensitive to insertion order in `entity_dict.json`.
   - `impact/classify.py` deduplicates `linked_posts` by `post.source_id` in SQL query order without an explicit `ORDER BY RawPost.post_id`.
6. **Missing Experiment Harness & Artifact Logging**:
   - No experiment runner records random seeds, model revisions, config hashes, environment metadata, or timestamped output artifacts (`evaluate_ablation.py` prints JSON only to stdout).
