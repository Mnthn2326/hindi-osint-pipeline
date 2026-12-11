# Sacred Consensus Component Ablation & Hyperparameter Sensitivity Report

- **Leak-Free Evaluation Protocol:** Hyperparameter selection performed strictly on Validation seeds `[11, 22, 33]`; ablations and final confirmation evaluated on disjoint Held-Out Test seeds `[42, 101, 202]`.

## 1. Leave-One-Out Component Ablation Study (Held-Out Test, Mean ± Std)

| Variant | Accuracy (± Std) | Δ Acc | Macro-F1 (± Std) | Δ F1 | Dup-Phase Acc | Post-Rec Acc | Final Swing Trust | Runtime (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `complete` | 0.9697 (±0.0227) | +0.0000 | 0.9728 (±0.0203) | +0.0000 | 1.0000 | 1.0000 | 0.8631 | 1907.2 |
| `no_adaptive_trust` | 0.6666 (±0.0086) | -0.3031 | 0.7297 (±0.0092) | -0.2431 | 0.1667 | 0.9000 | 0.5000 | 1892.7 |
| `no_ema_evolution` | 0.9697 (±0.0086) | +0.0000 | 0.9745 (±0.0093) | +0.0017 | 1.0000 | 0.9833 | 0.7630 | 1899.0 |
| `no_outlet_dedup` | 0.9697 (±0.0227) | +0.0000 | 0.9728 (±0.0203) | +0.0000 | 1.0000 | 1.0000 | 0.8631 | 2228.8 |
| `no_syndication_det` | 0.9576 (±0.0309) | -0.0121 | 0.9631 (±0.0269) | -0.0097 | 0.9445 | 1.0000 | 0.8626 | 2.2 |
| `no_confidence_weight` | 0.9576 (±0.0309) | -0.0121 | 0.9333 (±0.0520) | -0.0395 | 1.0000 | 1.0000 | 0.8876 | 1921.8 |
| `no_disagreement_entropy` | 0.8970 (±0.0227) | -0.0727 | 0.6997 (±0.0198) | -0.2731 | 1.0000 | 1.0000 | 0.8631 | 1919.5 |
| `no_quarantine` | 0.9091 (±0.0393) | -0.0606 | 0.9231 (±0.0338) | -0.0497 | 0.8611 | 0.9667 | 0.7402 | 1916.7 |
| `no_recovery` | 0.9697 (±0.0227) | +0.0000 | 0.9728 (±0.0203) | +0.0000 | 1.0000 | 1.0000 | 0.3723 | 1912.5 |

## 2. Situation Criticality Index (Component #9) Ablation & Weight Sensitivity (Held-Out Test)

- **Best SCI Weights on Validation Split:** `severity_heavy_0.50_0.25_0.15_0.10`

| Weight Configuration | Status Accuracy | Macro-F1 | ESCALATING F1 |
|---|---:|---:|---:|
| `default_0.35_0.25_0.20_0.20` | 0.8333 | 0.7592 | 0.6857 |
| `uniform_0.25_0.25_0.25_0.25` | 0.8139 | 0.7262 | 0.5797 |
| `severity_heavy_0.50_0.25_0.15_0.10` | 0.8417 | 0.7857 | 0.7957 |
| `drift_aware_0.30_0.40_0.15_0.15` | 0.8222 | 0.7348 | 0.6061 |
| `controversy_aware_0.30_0.20_0.20_0.30` | 0.8139 | 0.7350 | 0.6133 |
| `no_sci_severity_only_1_0_0_0` | 0.6972 | 0.6833 | 0.5000 |

## 3. Hyperparameter Sensitivity Curves (Validation Split Only)

### `ema_alpha`
| Value | Accuracy (± Std) | Macro-F1 (± Std) | Post-Rec Acc | Outlier F1 | Auth F1 |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.9757 (±0.0172) | 0.9817 (±0.0130) | 0.9833 | 0.8899 | 1.0000 |
| 0.1 | 0.9757 (±0.0172) | 0.9817 (±0.0130) | 0.9833 | 0.9201 | 1.0000 |
| 0.15 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |
| 0.25 | 0.9818 (±0.0149) | 0.9862 (±0.0112) | 0.9833 | 0.9442 | 1.0000 |
| 0.4 | 0.9818 (±0.0149) | 0.9862 (±0.0112) | 0.9833 | 0.9353 | 1.0000 |
| 0.6 | 0.9818 (±0.0149) | 0.9862 (±0.0112) | 0.9833 | 0.9284 | 0.9524 |

### `trust_auth_threshold`
| Value | Accuracy (± Std) | Macro-F1 (± Std) | Post-Rec Acc | Outlier F1 | Auth F1 |
|---:|---:|---:|---:|---:|---:|
| 0.55 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |
| 0.6 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |
| 0.65 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |
| 0.75 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |
| 0.85 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 0.6667 |

### `trust_block_threshold`
| Value | Accuracy (± Std) | Macro-F1 (± Std) | Post-Rec Acc | Outlier F1 | Auth F1 |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.8777 | 1.0000 |
| 0.3 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9158 | 1.0000 |
| 0.4 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |
| 0.5 | 0.9879 (±0.0086) | 0.9908 (±0.0065) | 1.0000 | 0.9374 | 1.0000 |
| 0.6 | 0.7030 (±0.1588) | 0.7588 (±0.1300) | 0.8333 | 0.7070 | 0.6667 |

### `branch_deviation_threshold`
| Value | Accuracy (± Std) | Macro-F1 (± Std) | Post-Rec Acc | Outlier F1 | Auth F1 |
|---:|---:|---:|---:|---:|---:|
| 0.4 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9049 | 1.0000 |
| 0.6 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9687 | 1.0000 |
| 0.85 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |
| 1.1 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.7445 | 1.0000 |
| 1.4 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.5640 | 1.0000 |

### `mixed_disagreement_threshold`
| Value | Accuracy (± Std) | Macro-F1 (± Std) | Post-Rec Acc | Outlier F1 | Auth F1 |
|---:|---:|---:|---:|---:|---:|
| 0.45 | 0.6424 (±0.0227) | 0.6270 (±0.0377) | 0.7500 | 0.9341 | 1.0000 |
| 0.55 | 0.8667 (±0.0227) | 0.8207 (±0.0202) | 0.9167 | 0.9341 | 1.0000 |
| 0.65 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |
| 0.75 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |
| 0.85 | 0.9818 (±0.0149) | 0.9862 (±0.0113) | 1.0000 | 0.9341 | 1.0000 |

## 4. Validation-Selected Generalization Check & Structural Findings

- **Validation-Selected Parameters:** `{"ema_alpha": 0.25, "trust_auth_threshold": 0.55, "trust_block_threshold": 0.5, "branch_dev_threshold": 0.6, "mixed_disagr_threshold": 0.65}`
- **Held-Out Test Performance Using Val-Selected Config:** Accuracy = `0.9515 (±0.0227)`, Macro-F1 = `0.9412 (±0.0333)` vs Default `complete` Accuracy = `0.9697`.
- **Non-Contributing / Trade-Off Observations:** Thresholds such as `TRUST_AUTH_THRESHOLD` and `BRANCH_DEVIATION_THRESHOLD` govern downstream alerting/status labels (`Auth F1`, `Outlier F1`) without altering `Accuracy`/`Macro-F1` directly; `no_syndication_det` yields huge speedups (`runtime_ms`) at the expense of severe duplication failure; permanent quarantine (`no_recovery`) freezes `swing_good` permanently after a temporary glitch.

## 5. Generated Visualizations

- `research\results\ablation_components.png`
- `research\results\sensitivity_hyperparameters.png`
- `research\results\sensitivity_sci_weights.png`
