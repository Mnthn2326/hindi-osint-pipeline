# Deduplication, Outlet Normalization & Syndication Discounting

**Modified Modules:** [`db/models.py`](file:///d:/Projects/ERI/OSINT/db/models.py), [`ingestion/common.py`](file:///d:/Projects/ERI/OSINT/ingestion/common.py), [`preprocessing/dedup.py`](file:///d:/Projects/ERI/OSINT/preprocessing/dedup.py), [`preprocessing/clean.py`](file:///d:/Projects/ERI/OSINT/preprocessing/clean.py), [`impact/classify.py`](file:///d:/Projects/ERI/OSINT/impact/classify.py), [`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py)  
**Evaluation Script & Dataset:** [`research/experiments/evaluate_dedup.py`](file:///d:/Projects/ERI/OSINT/research/experiments/evaluate_dedup.py), [`research/datasets/dedup_benchmark.json`](file:///d:/Projects/ERI/OSINT/research/datasets/dedup_benchmark.json)

---

## 1. Architectural Changes

### 1.1 URL-Independent Outlet Normalization & Relational Lineage
- Added `RawPost.outlet` and `EventEntityImpact.post_id`, `EventEntityImpact.outlet` in [`db/models.py`](file:///d:/Projects/ERI/OSINT/db/models.py) (with Alembic migration [`d4e5f6a7b8c9_add_outlet_and_impact_post_id.py`](file:///d:/Projects/ERI/OSINT/db/migrations/versions/d4e5f6a7b8c9_add_outlet_and_impact_post_id.py)).
- Added `normalize_outlet_identity()` in [`ingestion/common.py`](file:///d:/Projects/ERI/OSINT/ingestion/common.py) while keeping `extract_outlet()` intact for backward compatibility:
  - Prioritizes explicit publisher metadata (`entry["outlet"]`) over aggregator URLs (e.g., `news.google.com`).
  - Strips mobile/AMP/language subdomains (`www.`, `m.`, `mobile.`, `amp.`, `hindi.`, `epaper.`, `rss.`, `feeds.`, `beta.`) and resolves editorial/domain aliases via `OUTLET_ALIAS_MAP` (e.g., `m.bbc.co.uk`, `www.bbc.com`, and `"BBC Hindi"` all normalize to `"bbc.com"`).
- `EventPostMap` continues to store every article-to-event link (`event_id`, `post_id`), while `RawPost.outlet` and `EventEntityImpact.(post_id, outlet)` preserve article-to-outlet lineage.

### 1.2 Preventing Multiple Votes from One Outlet
- **Impact stage (`impact/classify.py`):** `select_representative_outlet_impacts()` groups NLI predictions per `(event_id, entity_id)` by canonical `outlet` and persists at most one representative `EventEntityImpact` row per `(event_id, entity_id, outlet)` (highest confidence, tie-broken by `post_id`), recording both `post_id` and `outlet`.
- **Consensus stage (`consensus/aggregate.py`):** `collapse_outlet_claims()` acts as a defensive second barrier, collapsing any duplicate or URL-variant rows from the same canonical outlet on `(event_id, entity_id)` into a single outlet vote before consensus scoring.

### 1.3 Near-Duplicate & Cross-Outlet Syndication Handling
- **Same-outlet near-duplicates (`preprocessing/clean.py`):** Near-duplicate articles originating from the *same* canonical outlet are marked `skipped_duplicate` so one outlet does not ingest repetitive edits of its own story.
- **Cross-outlet syndicated articles (`consensus/aggregate.py`):** Syndicated articles from *different* outlets are **preserved** (`status="kept"`) to maintain full article-to-outlet and article-to-event provenance. Within each `(event_id, entity_id)`, `compute_syndication_factors()` groups distinct outlets' articles using `cluster_syndicated_articles()` (complete-linkage clustering over `preprocessing/dedup.py` similarity) and assigns each member of a cluster of size $m$ a syndication factor $1/m$. Both `compute_sacred_consensus` voting weights and `compute_weighted_disagreement` entropy counts are scaled by $1/m$, so $m$ syndicated copies contribute **1 effective independent source vote** rather than $m$ votes. Independent reports ($m = 1$) retain full weight $1.0$.

---

## 2. Controlled Evaluation: MinHash vs. SimHash vs. TF-IDF Cosine vs. Hybrid

Evaluated reproducibly via `python -m research.experiments.evaluate_dedup` on 26 controlled Hindi news pairs (15 positive: 4 exact duplicates, 5 minor paraphrases, 6 syndicated articles; 11 hard negatives: 6 independent articles on the same event, 5 articles with identical/similar headlines and divergent bodies).

### 2.1 Observed Benchmark Results

| Method | Best Threshold | Precision | Recall | F1 | F1 @ `0.92` (Recall @ `0.92`) |
|---|---:|---:|---:|---:|---:|
| `minhash` (128-perm, word 3 + char 5) | `0.20` | `0.9286` | `0.8667` | `0.8966` | `0.4211` (`0.2667`) |
| `simhash` (64-bit TF-weighted) | `0.65` | `1.0000` | `0.8000` | `0.8889` | `0.4211` (`0.2667`) |
| `tfidf_cosine` (char_wb 3–5) | `0.25`–`0.35` | `1.0000` | `1.0000` | `1.0000` | `0.4211` (`0.2667`) |
| `hybrid` (no body guard) | `0.25` | `1.0000` | `1.0000` | `1.0000` | `0.4211` (`0.2667`) |
| `hybrid_body_guard` (`0.5*MH + 0.5*TFIDF`, body-gated) | `0.25` | `1.0000` | `0.9333` | `0.9655` | `0.4211` (`0.2667`) |
| `hybrid_body_guard` (calibrated operating point) | `0.30` | `1.0000` | `0.8667` | `0.9286` | — |

*(Note: Dense SBERT `embedding_cosine` could not run in this environment because `huggingface-hub==1.33.0` conflicts with `sentence-transformers` import requirements.)*

### 2.2 Category Mean Scores & Effect of Body Guard (`hybrid` vs `hybrid_body_guard`)

| Category | Expected | `hybrid` Mean Score | `hybrid_body_guard` Mean Score |
|---|---|---:|---:|
| `exact_duplicate` (4) | Duplicate | `1.0000` | `1.0000` |
| `syndicated_article` (6) | Duplicate | `0.5682` | `0.6399` |
| `minor_paraphrase` (5) | Duplicate | `0.3219` | `0.2947` |
| `similar_headline_different_content` (5) | Non-duplicate | `0.1578` | `0.0916` |
| `independent_same_event` (6) | Non-duplicate | `0.1032` | `0.0851` |

---

## 3. Threshold Selection & Limitations

1. **Why `threshold = 0.92` fails:** Across all evaluated methods, `0.92` detects only the 4 exact duplicates (`Recall = 0.2667`, `F1 = 0.4211`), missing **100% of syndicated articles and paraphrases**.
2. **Selected Operating Point (`DEFAULT_HYBRID_THRESHOLD = 0.30`):** In `hybrid_body_guard`, `0.25` maximizes F1 (`0.9655`), while `0.30` (`Precision = 1.0000`, `Recall = 0.8667`, `F1 = 0.9286`) preserves a wider safety margin above hard negatives (`similar_headline_different_content` mean `0.0916`, `independent_same_event` mean `0.0851`) to avoid false merges of independent reporting. All thresholds remain configurable via `DEDUP_METHOD` / `DEDUP_THRESHOLD` env vars and function arguments.
3. **Why Body Gating Matters:** `body_guard=True` reduces `similar_headline_different_content` similarity by `42%` (`0.1578 -> 0.0916`) while raising `syndicated_article` similarity (`0.5682 -> 0.6399`) when wire outlets rewrite headlines over shared agency bodies.
4. **Limitations:**
   - The benchmark (`N = 26`) is a controlled Hindi test set rather than a large-scale annotated real-world news corpus; thresholds must be re-validated once a human-annotated Hindi syndication corpus is collected.
   - Heavy abstractive paraphrasing with disjoint vocabulary (synonym replacement across every clause) exhibits lower lexical overlap (`~0.29`) and requires calibrated semantic embeddings alongside body gating.
   - Short RSS snippets lacking a multi-sentence body (`< 50` chars) cannot benefit from `body_guard` separation and rely solely on headline/snippet similarity.
