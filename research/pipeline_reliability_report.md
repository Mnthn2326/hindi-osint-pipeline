# Pipeline Reliability Report

This report documents the remediation and verification of seven structural reliability issues across the Hindi OSINT Entity Impact Pipeline, including empirical evaluations of adaptive temporal clustering windows and entity extraction modes (**A. NER-only**, **B. Dictionary-only**, **C. Hybrid NER + Dictionary**).

---

## 1. Issue-by-Issue Remediation Analysis

### Issue 1: Explicit `post_id` Relationships in Consensus Aggregation (and Serving/Alerts)
- **Existing Problem:** `consensus/aggregate.py`, `api/main.py` (`get_event_impacts`, `get_entity_drift`), `alerts/notify.py` (`collect_active_alerts`), and `db/demo_seed.py` joined `EventEntityImpact` to `RawPost` solely via `source_id`. Because `RawPost.source_id` is non-unique (`content_hash = sha256(title|link)`), title updates at the same URL caused SQL join multiplication, ambiguous timestamps, and missing article lineage.
- **Proposed Solution:**
  - `EventEntityImpact.post_id` (FK to `raw_posts.post_id`) and `EventEntityImpact.outlet` are populated in [`impact/classify.py`](file:///d:/Projects/ERI/OSINT/impact/classify.py) and [`db/demo_seed.py`](file:///d:/Projects/ERI/OSINT/db/demo_seed.py).
  - [`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py), [`api/main.py`](file:///d:/Projects/ERI/OSINT/api/main.py), and [`alerts/notify.py`](file:///d:/Projects/ERI/OSINT/alerts/notify.py) join `RawPost` on explicit `post_id` when non-null (falling back to `source_id` for legacy rows) and deduplicate impact records by `(event_id, entity_id, post_id)`.
- **Automated Tests:** `test_process_batch_event_level_update_and_dedup` ([`consensus/test_aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/test_aggregate.py)), plus all existing mocked DB tests in [`api/test_main.py`](file:///d:/Projects/ERI/OSINT/api/test_main.py) and [`alerts/test_notify.py`](file:///d:/Projects/ERI/OSINT/alerts/test_notify.py).
- **Backward Compatibility:** Fully compatible with legacy `EventEntityImpact` rows (`post_id=NULL`) and `SimpleNamespace` test mocks via `or_(and_(post_id IS NOT NULL, ...), and_(post_id IS NULL, ...))`.
- **Potential Side Effects:** If `RawPost` rows are deleted (`ondelete="SET NULL"`), `EventEntityImpact.post_id` reverts to `NULL` and falls back to `source_id` matching without cascading consensus loss.

### Issue 2: Temporal Constraints in Incremental Event Clustering
- **Existing Problem:** `assign_to_existing_centroids()` and `process_batch()` in [`clustering/cluster.py`](file:///d:/Projects/ERI/OSINT/clustering/cluster.py) attached new posts purely by cosine similarity (`>= 0.78`) with zero time bounds, merging recurring monthly events (e.g., RBI MPC decisions, market swings) into stale historical clusters.
- **Proposed Solution:**
  - Added category-aware adaptive temporal windows (`CATEGORY_TEMPORAL_WINDOWS_HOURS`: `72h` flash/market/weather, `168h` policy/macro/earnings, `336h` ongoing legal/geopolitical, `168h` default) via `infer_event_temporal_category()` and `get_temporal_window_hours()`, plus optional `time_decay_half_life_hours` and `INCREMENTAL_TIME_WINDOW_HOURS` / `--window-hours` override.
  - Updated `process_batch()` to track latest event post timestamps, enforce per-event temporal windows, and anchor new `Event.created_at` to `min(published_at)` of cluster posts.
- **Automated Tests:** `test_temporal_window_blocks_stale_recurring_merge` and `test_adaptive_category_windows_and_evaluation` in [`clustering/test_cluster.py`](file:///d:/Projects/ERI/OSINT/clustering/test_cluster.py).
- **Backward Compatibility:** Calling `assign_to_existing_centroids(post_ids, embeddings, event_centroids)` without timestamp arguments preserves exact original pure-cosine behavior.
- **Potential Side Effects:** Undated posts (`published_at=None`) skip temporal gating; keyword-based category inference defaults to `168h` for unrecognized event topics, which may split slow multi-week developments unless overridden via `--window-hours`.

### Issue 3: Ambiguous Entity Aliases and Dictionary Matching
- **Existing Problem:** Auditing [`entities/entity_dict.json`](file:///d:/Projects/ERI/OSINT/entities/entity_dict.json) revealed **200 entities, 773 aliases, and 170 cross-entity substring overlaps** (`len >= 4`, e.g., `"भारत"` in 17 entities, `"स्टेट"` in `State Bank of India` and `Real Estate`). `resolve_entity()` in [`entities/extract.py`](file:///d:/Projects/ERI/OSINT/entities/extract.py) iterated `alias_map` in unsorted insertion order in step 3 and matched short English/Hindi acronyms (`"us"`, `"up"`, `"it"`, `"आप"`, `"सोना"`, `"दवा"`) without case or context disambiguation.
- **Proposed Solution:**
  - Replaced sequential boundary matching with zero-width lookbehind/lookahead longest-first regex (`compile_alias_matcher`).
  - Restricted step-3 `word_lower in alias` substring matching to **unique, unambiguous** `entity_id` matches (`len(matching_eids) == 1`) and sorted step-3 `alias in word_lower` longest-first.
  - Added `CASE_SENSITIVE_ACRONYMS` (`us`, `up`, `it`, `sp`, `ed`, `mod`) and `AMBIGUOUS_CONTEXT_CUES` (`आप`, `सपा`, `सोना`, `दवा`, `बिजली`, `बारिश`, `निर्यात`, `छात्र`) requiring uppercase/NER-tag or domain context cues.
- **Automated Tests:** `test_ambiguous_substring_collision_and_case_guards` in [`entities/test_extract.py`](file:///d:/Projects/ERI/OSINT/entities/test_extract.py) (all existing `TestExtract` tests also pass).
- **Backward Compatibility:** Direct span resolution of `"आप"` via `resolve_entity("आप", alias_map)` continues to pass for existing unit tests, while raw-text scanning and ambiguous partial stems are safely guarded.
- **Potential Side Effects:** Overly broad context keywords in a long article (e.g., `"सरकार"` appearing in a different paragraph from pronoun `"आप"`) could still trigger a false positive in `dict_only` mode unless context cues are scoped to sentence level in future work.

### Issue 4: Hybrid NER + Dictionary Entity Extraction
- **Existing Problem:** [`entities/extract.py`](file:///d:/Projects/ERI/OSINT/entities/extract.py) relied exclusively on NER spans resolved via dictionary, missing domain concepts (`Macro Indicator`, `Sector`, `Index`, `Social Group`) that standard `PER/ORG/LOC` NER models fail to tag.
- **Proposed Solution:** Implemented `extract_entities_from_texts(..., mode=...)` supporting `"ner_only"`, `"dict_only"`, and `"hybrid"` (default, CLI `--mode`, env `ENTITY_EXTRACTION_MODE`). `"hybrid"` combines contextual NER span resolution (preserving OOV discovery into `discovered_candidates.json`) with ambiguity-guarded dictionary matching.
- **Automated Tests:** `test_ner_only_dict_only_and_hybrid_modes` in [`entities/test_extract.py`](file:///d:/Projects/ERI/OSINT/entities/test_extract.py).
- **Backward Compatibility:** `process_batch()` defaults to `"hybrid"`, with `"ner_only"` and `"dict_only"` selectable via CLI/env without schema changes.
- **Potential Side Effects:** `"hybrid"` increases entity recall per event, which increases the number of `(event_id, entity_id)` pairs sent to NLI classification in `impact/classify.py`.

### Issue 5: Deterministic Language Detection Using `DetectorFactory.seed = 0`
- **Existing Problem:** `langdetect.detect_langs()` uses randomized n-gram sampling, producing non-deterministic accept/reject outcomes on short or code-mixed Hindi-English strings.
- **Proposed Solution:** Set `DetectorFactory.seed = 0` both at module import and immediately before `detect_langs(text)` inside `is_hindi_or_codemixed()` in [`preprocessing/clean.py`](file:///d:/Projects/ERI/OSINT/preprocessing/clean.py).
- **Automated Tests:** `test_langdetect_determinism_under_perturbed_seed` in [`preprocessing/test_clean.py`](file:///d:/Projects/ERI/OSINT/preprocessing/test_clean.py).
- **Backward Compatibility:** Identical public API and language heuristic behavior.
- **Potential Side Effects:** Setting class-level `DetectorFactory.seed` is process-global; in multi-threaded callers, concurrent mutations to `DetectorFactory.seed` by unrelated code would not be thread-isolated.

### Issue 6: Consistent Event and Entity Identifiers
- **Existing Problem:** `clustering/embed.py` and `clustering/cluster.py` keyed `embeddings.npz` strictly by integer `post_id` without checking `cleaned_text_hash` (risking silent stale-vector reuse after DB resets), `cluster.py` ignored `RawPost.embedding`, and `EventEntity` / `RawPost` queries lacked deterministic ordering.
- **Proposed Solution:**
  - `clustering/embed.py` persists `cleaned_text_hashes` in `clustering/embeddings.npz` and invalidates stale entries on hash mismatch.
  - `clustering/cluster.py` validates `cleaned_text_hash` when loading `.npz` and falls back to `RawPost.embedding` in Postgres.
  - `entities/extract.py` sorts `matched_entity_ids` and warns on duplicate alias mappings in `sync_entity_dict()`.
- **Automated Tests:** Covered across `clustering/test_cluster.py`, `consensus/test_aggregate.py`, and `entities/test_extract.py`.
- **Backward Compatibility:** Older `.npz` files without `cleaned_text_hashes` remain readable without migration.
- **Potential Side Effects:** Recomputing invalidated embeddings requires `SentenceTransformer` model availability during `clustering.embed`.

### Issue 7: Reproducible Model Loading and Inference Configuration
- **Existing Problem:** `embed.py`, `extract.py`, and `impact/classify.py` loaded HuggingFace models without revision pins, offline flags, global RNG seeding, or configuration provenance logging.
- **Proposed Solution:** Added [`reproducibility.py`](file:///d:/Projects/ERI/OSINT/reproducibility.py) (`set_global_seed`, `get_inference_config`, `build_hf_load_kwargs`, `log_inference_config`) integrated into [`clustering/embed.py`](file:///d:/Projects/ERI/OSINT/clustering/embed.py), [`clustering/cluster.py`](file:///d:/Projects/ERI/OSINT/clustering/cluster.py), [`entities/extract.py`](file:///d:/Projects/ERI/OSINT/entities/extract.py), and [`impact/classify.py`](file:///d:/Projects/ERI/OSINT/impact/classify.py), supporting `OSINT_SEED`, `HF_LOCAL_FILES_ONLY`, `EMBED_MODEL_REVISION`, `NER_MODEL_REVISION`, and `NLI_MODEL_REVISION`.
- **Automated Tests:** `test_reproducibility_helpers` in [`entities/test_extract.py`](file:///d:/Projects/ERI/OSINT/entities/test_extract.py).
- **Backward Compatibility:** When revision env vars are unset, loaders fall back cleanly to default HuggingFace resolution.
- **Potential Side Effects:** Setting `torch.backends.cudnn.deterministic = True` can slightly reduce GPU throughput in exchange for bitwise reproducibility.

---

## 2. Empirical Investigation: Fixed vs. Adaptive Temporal Clustering Windows

Executed via `python -m research.experiments.evaluate_clustering_windows` across 3 seed events (flash market crash, RBI MPC policy, ongoing Supreme Court probe) and 6 incoming posts spanning 18h to 960h:

| Window Mode | ARI | Homogeneity | Completeness | V-Measure | False Merges | False Splits | Exact Matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unbounded` | `0.4286` | `0.6332` | `1.0000` | `0.7754` | `3` | `0` | `3 / 6` |
| `fixed_24h` | `0.4783` | `1.0000` | `0.8492` | `0.9185` | `0` | `2` | `4 / 6` |
| `fixed_72h` | `0.4783` | `1.0000` | `0.8492` | `0.9185` | `0` | `2` | `4 / 6` |
| `fixed_168h` | `0.5263` | `0.8777` | `0.9081` | `0.8927` | `1` | `1` | `4 / 6` |
| `fixed_336h` | `0.7209` | `0.8777` | `1.0000` | `0.9349` | `1` | `0` | `5 / 6` |
| `adaptive` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0`** | **`0`** | **`6 / 6`** |

**Conclusion:** No single fixed window succeeds across all categories—short windows (`24h`–`72h`) fragment multi-day policy (`96h`) and legal (`240h`) events, while longer fixed windows (`168h`–`336h`) falsely merge distinct flash market crashes (`120h`). Category-aware adaptive windows resolve both failure modes.

---

## 3. Entity Extraction Comparison: NER-Only vs. Dictionary-Only vs. Hybrid

Executed via `python -m research.experiments.evaluate_entities --with-live-ner` on [`research/datasets/ner_benchmark.json`](file:///d:/Projects/ERI/OSINT/research/datasets/ner_benchmark.json) (10 Hindi OSINT test cases including ambiguous words `"आप"`, `"us"`, `"up"`, `"it"`, `"सोना"`, `"दवा"` and non-NER `Macro Indicator`/`Sector` entities):

| Mode | Precision | Recall | F1 | TP / FP / FN | Notes |
|---|---:|---:|---:|---:|---|
| `A. ner_only_ner_proxy` | `1.0000` | `0.5455` | `0.7059` | `12 / 0 / 10` | Standard `PER/ORG/LOC` spans miss `Repo Rate`, `CPI Inflation`, `Gold`, `Banking/Aviation/IT Sector`, `Exporters`, `Retail Investors`. |
| `B. dict_only_live` | `1.0000` | `0.9545` | `0.9767` | `21 / 0 / 1` | Ambiguity guards prevent all 5 false positives (`FP=0`); misses inflected `"खुदरा निवेशकों"` and has no OOV discovery. |
| `C. hybrid_ner_proxy` | `1.0000` | `0.9545` | `0.9767` | `21 / 0 / 1` | Combines domain recall (`21/22`) with OOV mention discovery (`"श्रीहरिकोटा"`). |

- **Live `IndicNER` Execution Note:** Attempting `_load_ner_pipeline()` in this environment failed with `ImportError: huggingface-hub>=0.19.3,<1.0 is required..., but found huggingface-hub==1.33.0` (`transformers==4.38.2` installed in user site-packages vs `transformers==5.9.0` in `requirements.txt`). Live `IndicNER` weights were therefore not run; `A` and `C` above reflect the deterministic `PER/ORG/LOC` NER proxy alongside live `dict_only` execution.
