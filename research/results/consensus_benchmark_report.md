# Sacred Consensus vs. Truth Discovery Baselines: Benchmark Report

- **Real + Curated Events:** 24 multi-outlet events (`consensus/benchmark_events.json` + real Hindi corpus events)
- **Stress-Test Protocol:** 6 regimes × 40 events × 5 seeds (`[42, 101, 202, 303, 404]`), 20% source missingness

## 1. Real & Curated Benchmark (24 Multi-Outlet Events)

| Method | Accuracy | Macro-F1 | Cohen κ | Signed MAE | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|
| `majority_voting` | 0.8333 | 0.6597 | 0.7467 | 0.2706 | 0.2153 | 0.2610 |
| `confidence_weighted` | 0.8333 | 0.6597 | 0.7467 | 0.3112 | 0.2655 | 0.3364 |
| `dawid_skene` | 0.7083 | 0.4435 | 0.4799 | 0.3620 | 0.2403 | 0.5386 |
| `truthfinder` | 0.8333 | 0.6558 | 0.7513 | 0.5123 | 0.4641 | 0.6551 |
| `crh` | 0.9167 | 0.7083 | 0.8710 | 0.0991 | 0.1563 | 0.2549 |
| `sacred_consensus_v1` | 1.0000 | 1.0000 | 1.0000 | 0.1239 | 0.3282 | 0.2259 |
| `sacred_consensus_v2` | 0.9167 | 0.7173 | 0.8685 | 0.2035 | 0.2848 | 0.2712 |

## 2. Multi-Regime Stress Comparison (5-Seed Mean Accuracy & Stress-Subset Accuracy)

| Method | Duplicated (All / Wire-Stress) | Correlated (All / Bloc-Stress) | Minority Truth (All / Dissent / FQR) | Adversarial | Corruption+Recovery (All / Post-Rec) | Mixed Contested (All / Split) |
|---|---|---|---|---|---|---|
| `majority_voting` | 0.265 / 0.000 | 0.460 / 0.090 | 0.520 / 0.080 / n/a | 0.620 | 0.955 / 1.000 | 0.615 / 0.000 |
| `confidence_weighted` | 0.265 / 0.000 | 0.460 / 0.090 | 0.520 / 0.080 / n/a | 0.190 | 0.955 / 1.000 | 0.615 / 0.000 |
| `dawid_skene` | 0.260 / 0.000 | 0.295 / 0.223 | 0.435 / 0.037 / n/a | 0.755 | 0.975 / 0.973 | 0.585 / 0.000 |
| `truthfinder` | 0.265 / 0.000 | 0.430 / 0.060 | 0.465 / 0.032 / n/a | 0.860 | 0.975 / 0.973 | 0.610 / 0.000 |
| `crh` | 0.260 / 0.000 | 0.330 / 0.031 | 0.315 / 0.000 / n/a | 0.775 | 0.900 / 0.907 | 0.570 / 0.000 |
| `sacred_consensus_v1` | 0.815 / 0.858 | 0.530 / 0.496 | 0.385 / 0.079 / 0.60 | 0.950 | 0.925 / 0.947 | 0.570 / 0.000 |
| `sacred_consensus_v2` | 0.805 / 0.830 | 0.405 / 0.124 | 0.385 / 0.039 / 0.20 | 0.665 | 0.940 / 0.960 | 0.975 / 1.000 |

## 3. Macro-F1, Kappa & Calibration Across Regimes (Mean Over Regimes 1–5 Single-Truth & All 6)

| Method | Mean Acc (Single-Truth) | Mean Macro-F1 | Mean κ | Mean Signed MAE | Mean ECE | Mean Brier |
|---|---:|---:|---:|---:|---:|---:|
| `majority_voting` | 0.5640 | 0.5707 | 0.3648 | 0.5004 | 0.2735 | 0.5184 |
| `confidence_weighted` | 0.4780 | 0.4985 | 0.2591 | 0.5248 | 0.2736 | 0.5487 |
| `dawid_skene` | 0.5440 | 0.5533 | 0.3363 | 0.7179 | 0.4366 | 0.8736 |
| `truthfinder` | 0.5990 | 0.6034 | 0.4067 | 0.5356 | 0.2929 | 0.6586 |
| `crh` | 0.5160 | 0.5185 | 0.2946 | 0.5398 | 0.3293 | 0.7329 |
| `sacred_consensus_v1` | 0.7210 | 0.7121 | 0.5682 | 0.3675 | 0.3171 | 0.6013 |
| `sacred_consensus_v2` | 0.6400 | 0.7260 | 0.5706 | 0.4216 | 0.2269 | 0.4319 |

## 4. Methodological Fairness, Assumptions & Adaptations

- **Missing observations:** All 7 methods skip unobserved outlets (`item['observations']` contains only outlets reporting the event); zero neutral imputation is performed.
- **Offline Batch vs. Online Streaming:** Dawid–Skene, TruthFinder, and CRH run iteratively in full batch mode over all 40 events (seeing future observations simultaneously without warm-up handicaps); Majority Vote, Confidence-Weighted, SC-v1, and SC-v2 operate online chronologically.
- **Baseline Strengths Preserved:** Dawid–Skene uses full log-space EM with Laplace 0.5 smoothing and learns 3x3 confusion matrices capable of inverting systematic adversaries; TruthFinder uses negative-log unreliability weights with polarity implication propagation; CRH normalizes MSE loss per source by observed event count so missingness never skews weights.
- **3-Class vs. 4-Class (`mixed`) Disclosure:** Majority Vote, Confidence-Weighted, Dawid–Skene, TruthFinder, and CRH natively output single-truth categorical states (`positive`/`negative`/`neutral`), whereas SC-v1 and SC-v2 natively support `mixed`. Therefore Regimes 1–5 evaluate exclusively on 3 single-truth classes (where no baseline has a label-space disadvantage), while `real_curated_events` and Regime 6 test full 4-class mixed support.

## 5. Generated Visualizations

- `research\results\consensus_overall_comparison.png`
- `research\results\consensus_regime_heatmap.png`
- `research\results\consensus_minority_and_robustness.png`
