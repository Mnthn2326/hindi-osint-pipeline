# Entity-Level Reported-Impact Classification Benchmark Report

- **Dataset Split (Zero Article Overlap):** Train = 28 | Dev = 12 | Held-Out Test = 28
- **Held-Out Test Class Distribution:** `{"negative": 8, "positive": 7, "neutral": 6, "mixed": 7}`
- **Dev-Tuned Hyperparameters:** `{"lexicon_rule_full_ctx": {"mixed_min_polarity": 0.4, "mixed_balance_ratio": 0.3, "neutral_margin": 0.3}, "lexicon_rule_entity_ctx": {"mixed_min_polarity": 0.4, "mixed_balance_ratio": 0.3, "neutral_margin": 0.3}, "supervised_tfidf_logreg_full_ctx": {"C": 0.25}, "supervised_tfidf_logreg_entity_ctx": {"C": 0.5}}`

## 1. Held-Out Test Comparison Across Models & Contexts

| System | Accuracy | Macro-F1 | Pos F1 | Neg F1 | Neu F1 | Mix F1 | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lexicon_rule_full_ctx` | 0.5714 | 0.5642 | 0.8333 | 0.3636 | 0.5000 | 0.5600 | 0.3121 | 0.7626 |
| `lexicon_rule_entity_ctx` | 0.5714 | 0.5624 | 0.8333 | 0.3077 | 0.5000 | 0.6087 | 0.2992 | 0.7241 |
| `supervised_tfidf_logreg_full_ctx` | 0.4286 | 0.4329 | 0.3333 | 0.4211 | 0.2500 | 0.7273 | 0.1585 | 0.7356 |
| `supervised_tfidf_logreg_entity_ctx` | 0.3571 | 0.3500 | 0.2500 | 0.4000 | 0.2500 | 0.5000 | 0.0715 | 0.7272 |

## 2. Accuracy Across Challenging Slices (Held-Out Test)

| System | hindi | code_mixed | multi_entity | negation | sarcasm | ambiguous_context | long_article |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lexicon_rule_full_ctx` | 0.5556 | 0.6364 | 0.1818 | 0.5000 | 1.0000 | 1.0000 | 0.8000 |
| `lexicon_rule_entity_ctx` | 0.5556 | 0.6364 | 0.1818 | 0.5000 | 1.0000 | 1.0000 | 0.8000 |
| `supervised_tfidf_logreg_full_ctx` | 0.3889 | 0.4545 | 0.4545 | 0.2500 | 0.5000 | 0.6667 | 0.4000 |
| `supervised_tfidf_logreg_entity_ctx` | 0.2778 | 0.4545 | 0.3636 | 0.2500 | 0.5000 | 0.5000 | 0.4000 |

## 3. Per-Class Precision / Recall / F1 (Held-Out Test)

| System | Positive (P / R / F1) | Negative (P / R / F1) | Neutral (P / R / F1) | Mixed (P / R / F1) |
|---|---|---|---|---|
| `lexicon_rule_full_ctx` | 1.00 / 0.71 / 0.83 | 0.67 / 0.25 / 0.36 | 1.00 / 0.33 / 0.50 | 0.39 / 1.00 / 0.56 |
| `lexicon_rule_entity_ctx` | 1.00 / 0.71 / 0.83 | 0.40 / 0.25 / 0.31 | 1.00 / 0.33 / 0.50 | 0.44 / 1.00 / 0.61 |
| `supervised_tfidf_logreg_full_ctx` | 0.27 / 0.43 / 0.33 | 0.36 / 0.50 / 0.42 | 0.50 / 0.17 / 0.25 | 1.00 / 0.57 / 0.73 |
| `supervised_tfidf_logreg_entity_ctx` | 0.22 / 0.29 / 0.25 | 0.33 / 0.50 / 0.40 | 0.50 / 0.17 / 0.25 | 0.60 / 0.43 / 0.50 |

## 4. Confusion Matrices (Rows = Gold, Cols = Pred: pos / neg / neu / mix)

### `lexicon_rule_full_ctx`
- Matrix `['positive', 'negative', 'neutral', 'mixed']`: `[[5, 0, 0, 2], [0, 2, 0, 6], [0, 1, 2, 3], [0, 0, 0, 7]]`
### `lexicon_rule_entity_ctx`
- Matrix `['positive', 'negative', 'neutral', 'mixed']`: `[[5, 0, 0, 2], [0, 2, 0, 6], [0, 3, 2, 1], [0, 0, 0, 7]]`
### `supervised_tfidf_logreg_full_ctx`
- Matrix `['positive', 'negative', 'neutral', 'mixed']`: `[[3, 3, 1, 0], [4, 4, 0, 0], [3, 2, 1, 0], [1, 2, 0, 4]]`
### `supervised_tfidf_logreg_entity_ctx`
- Matrix `['positive', 'negative', 'neutral', 'mixed']`: `[[2, 3, 1, 1], [3, 4, 0, 1], [3, 2, 1, 0], [1, 3, 0, 3]]`

## 5. Skipped Models (Data / Environment Constraints)

- **`multilingual_zeroshot_nli_suite`**: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli: huggingface-hub>=0.19.3,<1.0 is required for a normal functioning of this module, but found huggingface-hub==1.33.0.
Try: `pip install transformers -U` or `pip install -e '.[dev]'` if you're working with git main`
- **`few_shot_llm`**: `Offline sandbox: no live LLM endpoint configured (pass llm_client to evaluate)`
- **`supervised_multilingual_encoder`**: `xlm-roberta-base: insufficient labeled training data (28 train examples < 100 threshold for stable 4-class transformer fine-tuning); supervised TF-IDF LogisticRegression evaluated instead.`

## 6. Generated Visualizations

- `research\results\impact_metrics_comparison.png`
- `research\results\impact_per_class_f1.png`
- `research\results\impact_slice_heatmap.png`
