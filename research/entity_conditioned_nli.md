# Entity-Conditioned Impact Classification & Evaluation Protocol

**Modified Modules:** [`impact/evidence.py`](file:///d:/Projects/ERI/OSINT/impact/evidence.py), [`impact/classify.py`](file:///d:/Projects/ERI/OSINT/impact/classify.py), [`db/models.py`](file:///d:/Projects/ERI/OSINT/db/models.py)  
**Migration:** [`e5f6a7b8c9d0_add_impact_evidence_and_intensity.py`](file:///d:/Projects/ERI/OSINT/db/migrations/versions/e5f6a7b8c9d0_add_impact_evidence_and_intensity.py)  
**Benchmark & Script:** [`research/datasets/impact_benchmark.json`](file:///d:/Projects/ERI/OSINT/research/datasets/impact_benchmark.json), [`research/experiments/evaluate_impact.py`](file:///d:/Projects/ERI/OSINT/research/experiments/evaluate_impact.py)

---

## 1. Implementation Summary

### 1.1 Entity-Conditioned Context Extraction (`impact/evidence.py`)
`extract_entity_context(text, aliases, mode=..., window_before=1, window_after=1, max_chars=1500)` produces an `EntityContext` containing the NLI premise (`context_text`), primary supporting `evidence_sentence`, all matched `evidence_sentences`, and `has_direct_mention`:
- **`full` (Baseline):** Preserves the full-article NLI input (`max_chars=1500`) for direct ablation against localized contexts.
- **`target_sentence`:** Extracts only sentences mentioning any entity alias using boundary-safe regex patterns (`find_entity_sentence_indices`), preventing cross-entity sentiment bleed in multi-entity articles.
- **`window`:** Expands each target sentence by `window_before=1` and `window_after=1`, plus conditional discourse extensions:
  - Extends left by 1 sentence when the preceding sentence ends with attribution framing (`_ATTRIBUTION_LEAD_RE`, e.g., `अधिकारियों ने बताया:`, `के अनुसार`).
  - Extends right by 1 sentence when the following sentence begins with negation/contrast/consequence markers (`_DISCOURSE_CONTINUATION_RE`, e.g., `हालांकि`, `लेकिन`, `खंडन`, `ख़ारिज`).

### 1.2 Hypothesis Templates, Intensity & Evidence Persistence (`impact/classify.py`, `db/models.py`)
- **`resolve_hypothesis_config()`**:
  - `template_lang="hi"`: Uses the entity's first Devanagari alias when available (`"इस घटना का {hindi_alias} पर {} प्रभाव है।"` with `["सकारात्मक", "नकारात्मक", "तटस्थ"]`), avoiding unnatural English-in-Hindi code-switching.
  - `template_lang="en"`: Uses `"This event has a {} impact on {canonical_name}."` with `["positive", "negative", "neutral"]`.
- **Dual Output & Schema Persistence:** `classify_texts_for_entity()` computes discrete `impact_label`, discrete `confidence`, normalized 3-class `probs`, continuous impact intensity `sentiment_score = P(positive) - P(negative)`, and `evidence_sentence`. `process_batch()` persists `sentiment_score`, `evidence_sentence`, and `context_mode` on `EventEntityImpact`.
- **No Premature Assumption:** `DEFAULT_CONTEXT_MODE` defaults to `"full"` (`IMPACT_CONTEXT_MODE` env var / `--context-mode` CLI flag) until live benchmark experiments establish whether `"window"` or `"target_sentence"` outperforms `"full"`.

---

## 2. Evaluation Design (`research/experiments/evaluate_impact.py`)

`research/datasets/impact_benchmark.json` provides 24 human-annotated Hindi diagnostic `(article, entity)` pairs across 5 categories:
- `multi_entity_contrast` (7 pairs across multi-entity articles with opposite/neutral impacts)
- `negation_reversal` (4 pairs with contrast/denial markers)
- `long_context_tail` (4 pairs where target entity impact appears after > 1,000 chars of background)
- `attribution_framing` (5 pairs testing reported claims/criticism)
- `neutral_factual` (4 pairs testing factual/procedural reporting vs. positive operations)

`evaluate_impact.py` evaluates all 6 configurations (`{full, target_sentence, window} × {hi, en}`) on:
1. **Macro-F1, Accuracy, and Per-Class F1** (`positive`, `negative`, `neutral`)
2. **Confidence Calibration:** 5-bin Expected Calibration Error (`ECE`), multi-class `Brier Score`, `mean_confidence`, and `overconfidence_gap`
3. **Continuous Intensity vs. Discrete Confidence:** `MAE`, `RMSE`, `Pearson r` against annotated intensity `[-1.0, +1.0]`, and `mean_abs_margin` (`|P(pos) - P(neg)|`)
4. **Error Category Breakdown:** Accuracy and failure IDs per diagnostic category plus `true->pred` confusion counts.

---

## 3. Execution Status & Environment Blocker

- **Verified Offline:** All context extraction, multi-entity separation, negation/attribution preservation, Hindi/English template generation, metric computation, and ablation pipeline wiring pass in deterministic unit tests (`impact/test_evidence.py`, `impact/test_classify.py`).
- **Live NLI Execution Blocked by Environment Version Mismatch:** Running `python -m research.experiments.evaluate_impact --local-only` against cached `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (`~/.cache/huggingface/hub/models--MoritzLaurer--mDeBERTa-v3-base-mnli-xnli`) failed during `from transformers import pipeline` with:
  ```text
  ImportError: huggingface-hub>=0.19.3,<1.0 is required for a normal functioning of this module, but found huggingface-hub==1.33.0.
  ```
  (The active Python installation has `transformers==4.38.2` + `huggingface-hub==1.33.0`, whereas `requirements.txt` pins `transformers==5.9.0`.)
- **Next Step to Collect Live Numbers:** Install matching environment dependencies (`pip install -r requirements.txt` inside a clean Python 3.11 venv) and run:
  ```bash
  python -m research.experiments.evaluate_impact --local-only --output research/results/impact_eval.json
  ```
