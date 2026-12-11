# Controlled Synthetic Adversarial Evaluation Report

> **Scope Limitation:** Controlled synthetic observations only; never claim real-world robustness from synthetic results alone.

- **Protocol:** 3 seeds (`[42, 101, 202]`), 36 synthetic events per scenario, 10 canonical outlets default

## 1. Comparative Accuracy Across All Scenarios (Mean ± Std)

| Scenario | `majority_voting` | `confidence_weighted` | `dawid_skene` | `truthfinder` | `crh` | `sacred_consensus_v1` | `sacred_consensus_v2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `normal_reporting` | 1.000 | 1.000 | 1.000 | 1.000 | 0.982 | 0.852 | 1.000 |
| `adversarial_10pct` | 0.991 | 0.991 | 0.991 | 0.991 | 0.972 | 0.880 | 1.000 |
| `adversarial_20pct` | 0.991 | 0.972 | 1.000 | 0.991 | 0.963 | 0.870 | 1.000 |
| `adversarial_30pct` | 0.972 | 0.796 | 1.000 | 1.000 | 0.907 | 0.824 | 0.982 |
| `adversarial_40pct` | 0.741 | 0.305 | 1.000 | 0.898 | 0.611 | 0.843 | 0.852 |
| `syndicated_content` | 0.259 | 0.259 | 0.259 | 0.259 | 0.361 | 0.843 | 0.898 |
| `coordinated_behavior` | 0.722 | 0.685 | 0.991 | 0.861 | 0.583 | 0.694 | 0.741 |
| `minority_truthful` | 0.509 | 0.509 | 0.343 | 0.445 | 0.343 | 0.213 | 0.417 |
| `cold_start_sources` | 0.722 | 0.722 | 0.972 | 0.880 | 0.528 | 0.815 | 0.833 |
| `sudden_corruption` | 0.880 | 0.639 | 0.963 | 0.926 | 0.833 | 0.926 | 0.685 |
| `recovery_penalized_sources` | 0.935 | 0.926 | 0.972 | 0.991 | 0.880 | 0.917 | 0.907 |
| `inconsistent_historical_reliability` | 0.667 | 0.667 | 0.630 | 0.639 | 0.556 | 0.574 | 0.574 |
| `missing_incomplete_reporting` | 0.806 | 0.806 | 0.917 | 0.898 | 0.861 | 0.481 | 0.694 |

## 2. Control-Variable Performance Curves (Accuracy)

### Sweep: `adversarial_ratio`
| Method | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---:|---:|---:|---:|---:|
| `majority_voting` | 1.000 | 0.991 | 0.991 | 0.972 | 0.741 |
| `confidence_weighted` | 1.000 | 0.991 | 0.972 | 0.796 | 0.305 |
| `dawid_skene` | 1.000 | 0.991 | 1.000 | 1.000 | 1.000 |
| `truthfinder` | 1.000 | 0.991 | 0.991 | 1.000 | 0.898 |
| `crh` | 0.982 | 0.972 | 0.963 | 0.907 | 0.611 |
| `sacred_consensus_v1` | 0.852 | 0.880 | 0.870 | 0.824 | 0.843 |
| `sacred_consensus_v2` | 1.000 | 1.000 | 1.000 | 0.982 | 0.852 |

### Sweep: `duplication_ratio`
| Method | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---:|---:|---:|---:|---:|
| `majority_voting` | 1.000 | 0.991 | 0.759 | 0.324 | 0.241 |
| `confidence_weighted` | 1.000 | 0.982 | 0.370 | 0.324 | 0.241 |
| `dawid_skene` | 0.991 | 1.000 | 0.982 | 0.324 | 0.241 |
| `truthfinder` | 1.000 | 0.991 | 0.917 | 0.324 | 0.241 |
| `crh` | 0.982 | 0.963 | 0.639 | 0.324 | 0.241 |
| `sacred_consensus_v1` | 0.907 | 0.880 | 0.907 | 0.833 | 0.611 |
| `sacred_consensus_v2` | 0.982 | 0.991 | 0.944 | 0.843 | 0.417 |

### Sweep: `source_correlation`
| Method | 0.0 | 0.25 | 0.5 | 0.75 | 0.9 |
|---|---:|---:|---:|---:|---:|
| `majority_voting` | 0.963 | 1.000 | 0.861 | 0.722 | 0.602 |
| `confidence_weighted` | 0.963 | 0.991 | 0.843 | 0.685 | 0.593 |
| `dawid_skene` | 1.000 | 1.000 | 0.982 | 0.991 | 1.000 |
| `truthfinder` | 0.982 | 1.000 | 0.954 | 0.861 | 0.852 |
| `crh` | 0.926 | 0.935 | 0.759 | 0.583 | 0.546 |
| `sacred_consensus_v1` | 0.435 | 0.444 | 0.574 | 0.694 | 0.722 |
| `sacred_consensus_v2` | 0.963 | 0.954 | 0.870 | 0.741 | 0.648 |

### Sweep: `missing_prob`
| Method | 0.0 | 0.2 | 0.4 | 0.6 |
|---|---:|---:|---:|---:|
| `majority_voting` | 0.806 | 0.806 | 0.870 | 0.750 |
| `confidence_weighted` | 0.806 | 0.806 | 0.861 | 0.750 |
| `dawid_skene` | 0.917 | 0.917 | 0.935 | 0.861 |
| `truthfinder` | 0.898 | 0.898 | 0.944 | 0.870 |
| `crh` | 0.861 | 0.861 | 0.870 | 0.722 |
| `sacred_consensus_v1` | 0.481 | 0.481 | 0.694 | 0.648 |
| `sacred_consensus_v2` | 0.694 | 0.694 | 0.787 | 0.667 |

## 3. Robustness & Failure Analysis (Observed Synthetic Findings)

- **Adversarial Breakdown (40% adversaries):** `SC-v1` achieved `0.843` vs `SC-v2` `0.852`.
- **Syndicated Flooding Gain:** `SC-v1` (`0.843`) preserved consensus cleanly over `majority_voting` (`0.259`).
- **Non-Copy Correlated Failure:** Under paraphrased correlated voting blocs (`coordinated_behavior`), `SC-v1` dropped to `0.694`, and under `minority_truthful` dissent both `SC-v1` (`0.213`) and `SC-v2` (`0.417`) failed to overcome the 8-to-2 non-copied majority.
- **Corruption & Recovery Trajectory (Seed 42):** At t=19 (end of corruption), `SC-v1` trust = `0.1613`, `SC-v2` trust = `0.3731`; by final event t=35, `SC-v1` recovered to `0.7481` and `SC-v2` to `0.6006` (noting SC-v1 recovery assumes ingestion quarantine in `ingestion/common.py` is bypassed).

## 4. Generated Visualizations

- `research\results\adversarial_scenario_matrix.png`
- `research\results\adversarial_sweep_curves.png`
- `research\results\adversarial_trust_trajectory.png`
