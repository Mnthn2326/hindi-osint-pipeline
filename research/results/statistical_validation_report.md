# Statistical Validation Audit Report

- **Reproducibility:** Python `3.11.9` | NumPy `1.26.4` | Platform `Windows-10-10.0.26300-SP0` | Seeds `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]` | Bootstrap `B=2000` | Correction: `Holm-Bonferroni step-down (alpha=0.05)`

## 1. Independent Experimental Units & Anti-Pseudo-Replication Design

- **Multi-Seed Truth Discovery & Ablation Streams:** `Independent simulated 36-event run per seed (K=10 seeds)` (events within a single stream share temporal trust state and are NEVER treated as independent i.i.d. points).
- **Real Consensus Benchmark:** `1 (event_id, entity_id) event cluster (N=24)`.
- **Event Clustering Benchmark:** `Gold events in held-out split (15 events, 46 articles)` (block-bootstrapped by whole event clusters).
- **Entity & Impact Benchmarks:** `Distinct articles (N=28)` & `Distinct source_article_id clusters (22 clusters, 28 test items)`.
- **Error Propagation Benchmark:** `12 independent gold events (24 nested (event, entity) targets)`.

## 2. Multi-Seed Truth Discovery vs. Sacred Consensus (`K = 10` Independent Seeds)

| Regime (Evaluated SC) | Baseline | SC Mean±Std | Base Mean±Std | Paired Δ Acc | 95% Boot CI | Cohen's d | Wilcoxon p | Holm Adj p | Sig? |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `syndicated_duplication` (`sacred_consensus_v1`) | `majority_voting` | 0.794±0.081 | 0.236±0.072 | +0.558 | [0.525, 0.5889] | +9.92 | 0.0020 | 0.0098 | YES |
| `syndicated_duplication` (`sacred_consensus_v1`) | `confidence_weighted` | 0.794±0.081 | 0.236±0.072 | +0.558 | [0.525, 0.5889] | +9.92 | 0.0020 | 0.0098 | YES |
| `syndicated_duplication` (`sacred_consensus_v1`) | `dawid_skene` | 0.794±0.081 | 0.228±0.067 | +0.567 | [0.5361, 0.5972] | +10.75 | 0.0020 | 0.0098 | YES |
| `syndicated_duplication` (`sacred_consensus_v1`) | `truthfinder` | 0.794±0.081 | 0.233±0.070 | +0.561 | [0.5306, 0.5889] | +11.14 | 0.0020 | 0.0098 | YES |
| `syndicated_duplication` (`sacred_consensus_v1`) | `crh` | 0.794±0.081 | 0.228±0.067 | +0.567 | [0.5361, 0.5972] | +10.75 | 0.0020 | 0.0098 | YES |
| `correlated_faction` (`sacred_consensus_v1`) | `majority_voting` | 0.472±0.296 | 0.428±0.071 | +0.044 | [-0.1, 0.1917] | +0.18 | 0.7520 | 1.0000 | no |
| `correlated_faction` (`sacred_consensus_v1`) | `confidence_weighted` | 0.472±0.296 | 0.428±0.071 | +0.044 | [-0.1, 0.1917] | +0.18 | 0.7520 | 1.0000 | no |
| `correlated_faction` (`sacred_consensus_v1`) | `dawid_skene` | 0.472±0.296 | 0.303±0.175 | +0.170 | [-0.0444, 0.3833] | +0.48 | 0.2109 | 0.8438 | no |
| `correlated_faction` (`sacred_consensus_v1`) | `truthfinder` | 0.472±0.296 | 0.397±0.075 | +0.075 | [-0.075, 0.2279] | +0.29 | 0.5391 | 1.0000 | no |
| `correlated_faction` (`sacred_consensus_v1`) | `crh` | 0.472±0.296 | 0.250±0.070 | +0.222 | [0.0583, 0.3972] | +0.79 | 0.0469 | 0.2344 | no |
| `truthful_minority` (`sacred_consensus_v1`) | `majority_voting` | 0.300±0.073 | 0.458±0.070 | -0.158 | [-0.1833, -0.1306] | -3.64 | 0.0020 | 0.0098 | YES |
| `truthful_minority` (`sacred_consensus_v1`) | `confidence_weighted` | 0.300±0.073 | 0.458±0.068 | -0.158 | [-0.1805, -0.1361] | -4.26 | 0.0020 | 0.0098 | YES |
| `truthful_minority` (`sacred_consensus_v1`) | `dawid_skene` | 0.300±0.073 | 0.336±0.072 | -0.036 | [-0.0861, 0.0195] | -0.40 | 0.2422 | 0.3125 | no |
| `truthful_minority` (`sacred_consensus_v1`) | `truthfinder` | 0.300±0.073 | 0.403±0.075 | -0.103 | [-0.1278, -0.0805] | -2.48 | 0.0020 | 0.0098 | YES |
| `truthful_minority` (`sacred_consensus_v1`) | `crh` | 0.300±0.073 | 0.258±0.064 | +0.042 | [-0.0083, 0.0889] | +0.51 | 0.1562 | 0.3125 | no |
| `adversarial_sensationalist` (`sacred_consensus_v1`) | `majority_voting` | 0.933±0.048 | 0.578±0.070 | +0.355 | [0.3222, 0.3944] | +5.82 | 0.0020 | 0.0098 | YES |
| `adversarial_sensationalist` (`sacred_consensus_v1`) | `confidence_weighted` | 0.933±0.048 | 0.155±0.057 | +0.778 | [0.7444, 0.814] | +12.96 | 0.0020 | 0.0098 | YES |
| `adversarial_sensationalist` (`sacred_consensus_v1`) | `dawid_skene` | 0.933±0.048 | 0.780±0.261 | +0.153 | [0.0194, 0.3166] | +0.57 | 0.4102 | 0.4102 | no |
| `adversarial_sensationalist` (`sacred_consensus_v1`) | `truthfinder` | 0.933±0.048 | 0.831±0.055 | +0.103 | [0.0667, 0.1416] | +1.60 | 0.0020 | 0.0098 | YES |
| `adversarial_sensationalist` (`sacred_consensus_v1`) | `crh` | 0.933±0.048 | 0.706±0.130 | +0.228 | [0.1583, 0.3055] | +1.74 | 0.0020 | 0.0098 | YES |
| `genuine_mixed_disagreement` (`sacred_consensus_v2`) | `majority_voting` | 0.981±0.019 | 0.600±0.019 | +0.381 | [0.3722, 0.3889] | +28.35 | 0.0020 | 0.0098 | YES |
| `genuine_mixed_disagreement` (`sacred_consensus_v2`) | `confidence_weighted` | 0.981±0.019 | 0.600±0.019 | +0.381 | [0.3722, 0.3889] | +28.35 | 0.0020 | 0.0098 | YES |
| `genuine_mixed_disagreement` (`sacred_consensus_v2`) | `dawid_skene` | 0.981±0.019 | 0.572±0.035 | +0.408 | [0.3917, 0.425] | +15.50 | 0.0020 | 0.0098 | YES |
| `genuine_mixed_disagreement` (`sacred_consensus_v2`) | `truthfinder` | 0.981±0.019 | 0.603±0.013 | +0.378 | [0.3694, 0.3861] | +26.32 | 0.0020 | 0.0098 | YES |
| `genuine_mixed_disagreement` (`sacred_consensus_v2`) | `crh` | 0.981±0.019 | 0.567±0.040 | +0.414 | [0.3917, 0.4361] | +10.88 | 0.0020 | 0.0098 | YES |

## 3. Leave-One-Out Component Ablations (`K = 10` Held-Out Seeds)

| Ablation (`complete - ablated`) | Complete±Std | Ablated±Std | Δ Acc | 95% Boot CI | Cohen's d | Wilcoxon p | Holm Adj p | Sig? |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `no_adaptive_trust` | 0.973±0.015 | 0.620±0.044 | +0.353 | [0.3255, 0.38] | +7.75 | 0.0020 | 0.0156 | YES |
| `no_ema_evolution` | 0.973±0.015 | 0.971±0.009 | +0.002 | [-0.0054, 0.0091] | +0.14 | 0.6250 | 1.0000 | no |
| `no_outlet_dedup` | 0.973±0.015 | 0.973±0.015 | +0.000 | [0.0, 0.0] | +0.00 | 1.0000 | 1.0000 | no |
| `no_syndication_det` | 0.973±0.015 | 0.962±0.023 | +0.011 | [0.0036, 0.0182] | +0.86 | 0.0625 | 0.3125 | no |
| `no_confidence_weight` | 0.973±0.015 | 0.967±0.022 | +0.005 | [0.0, 0.0145] | +0.44 | 0.5000 | 1.0000 | no |
| `no_disagreement_entropy` | 0.973±0.015 | 0.900±0.015 | +0.073 | [0.0727, 0.0727] | const Δ (σ≈0) | 0.0020 | 0.0156 | YES |
| `no_quarantine` | 0.973±0.015 | 0.938±0.035 | +0.035 | [0.02, 0.0492] | +1.39 | 0.0078 | 0.0469 | YES |
| `no_recovery` | 0.973±0.015 | 0.962±0.030 | +0.011 | [0.0, 0.0291] | +0.38 | 0.5000 | 1.0000 | no |

## 4. Real 24-Event Consensus McNemar's Tests (`SC-v1` vs. Baselines)

| Baseline | SC-v1 Only Right (b) | Base Only Right (c) | Exact McNemar p | Cohen's g | Holm Adj p | 95% Event Boot Δ CI | Sig? |
|---|---:|---:|---:|---:|---:|---|---|
| `majority_voting` | 4 | 0 | 0.1250 | 0.500 | 0.5000 | [0.0417, 0.3333] | no |
| `confidence_weighted` | 4 | 0 | 0.1250 | 0.500 | 0.5000 | [0.0417, 0.3333] | no |
| `dawid_skene` | 7 | 0 | 0.0156 | 0.500 | 0.0781 | [0.125, 0.5] | no |
| `truthfinder` | 4 | 0 | 0.1250 | 0.500 | 0.5000 | [0.0417, 0.3333] | no |
| `crh` | 2 | 0 | 0.5000 | 0.500 | 0.5000 | [0.0, 0.2083] | no |

## 5. Clustered Resampling Audits: Clustering, Entities, Impact & Error Propagation

- **Clustering `incremental_adaptive_vs_umap_hdbscan_bcubed_f1`** (15 events): ΔB3-F1 = `+0.1488`, 95% Cluster Boot CI `[-0.0324, 0.2236]`, Holm p = `0.3040` (Sig=False)
- **Clustering `incremental_adaptive_vs_agglomerative_bcubed_f1`** (15 events): ΔB3-F1 = `+0.0131`, 95% Cluster Boot CI `[0.0, 0.0444]`, Holm p = `0.7520` (Sig=False)
- **Entities Guarded vs Unguarded** (28 articles): ΔF1 = `+0.0062`, 95% Boot CI `[0.0, 0.016]`, Exact McNemar p = `1.0000` (b=1, c=0)
- **Impact `lexicon_entity_vs_full`** (22 article clusters): ΔMacro-F1 = `-0.0018`, 95% Cluster Boot CI `[-0.0117, 0.0156]`, Exact McNemar p = `1.0000`, Holm p = `1.0000` (Sig=False)
- **Impact `lexicon_entity_vs_sup_full`** (22 article clusters): ΔMacro-F1 = `+0.1666`, 95% Cluster Boot CI `[-0.0728, 0.4723]`, Exact McNemar p = `0.2668`, Holm p = `0.3740` (Sig=False)
- **Impact `lexicon_entity_vs_sup_entity`** (22 article clusters): ΔMacro-F1 = `+0.2124`, 95% Cluster Boot CI `[-0.0075, 0.4783]`, Exact McNemar p = `0.1460`, Holm p = `0.1680` (Sig=False)
- **Error Propagation `A_oracle` vs `B_pred_clusters`** (12 events): ΔRecall = `+0.1250`, 95% Event Boot CI `[0.0, 0.3077]`, Holm p = `0.2470` (Sig=False)
- **Error Propagation `A_oracle` vs `C_pred_entities`** (12 events): ΔRecall = `+0.2500`, 95% Event Boot CI `[0.0833, 0.4401]`, Holm p = `0.0140` (Sig=True)
- **Error Propagation `A_oracle` vs `D_pred_impact`** (12 events): ΔRecall = `+0.7917`, 95% Event Boot CI `[0.6071, 0.9545]`, Holm p = `0.0000` (Sig=True)
- **Error Propagation `A_oracle` vs `E_full_predicted`** (12 events): ΔRecall = `+0.7917`, 95% Event Boot CI `[0.6521, 0.9167]`, Holm p = `0.0000` (Sig=True)

## 6. Explicitly Identified Statistically Insignificant / Underpowered Findings

- 10-Seed Regime `correlated_faction` (`sacred_consensus_v1`) vs `majority_voting`: ΔAcc = +0.0444, Holm p = 1.0
- 10-Seed Regime `correlated_faction` (`sacred_consensus_v1`) vs `confidence_weighted`: ΔAcc = +0.0444, Holm p = 1.0
- 10-Seed Regime `correlated_faction` (`sacred_consensus_v1`) vs `dawid_skene`: ΔAcc = +0.1695, Holm p = 0.843752
- 10-Seed Regime `correlated_faction` (`sacred_consensus_v1`) vs `truthfinder`: ΔAcc = +0.0750, Holm p = 1.0
- 10-Seed Regime `correlated_faction` (`sacred_consensus_v1`) vs `crh`: ΔAcc = +0.2222, Holm p = 0.234375
- 10-Seed Regime `truthful_minority` (`sacred_consensus_v1`) vs `dawid_skene`: ΔAcc = -0.0361, Holm p = 0.3125
- 10-Seed Regime `truthful_minority` (`sacred_consensus_v1`) vs `crh`: ΔAcc = +0.0417, Holm p = 0.3125
- 10-Seed Regime `adversarial_sensationalist` (`sacred_consensus_v1`) vs `dawid_skene`: ΔAcc = +0.1528, Holm p = 0.410156
- Real 24-Event SC-v1 vs `majority_voting`: McNemar Holm-adjusted p = 0.5
- Real 24-Event SC-v1 vs `confidence_weighted`: McNemar Holm-adjusted p = 0.5
- Real 24-Event SC-v1 vs `dawid_skene`: McNemar Holm-adjusted p = 0.078125
- Real 24-Event SC-v1 vs `truthfinder`: McNemar Holm-adjusted p = 0.5
- Real 24-Event SC-v1 vs `crh`: McNemar Holm-adjusted p = 0.5
- 10-Seed Ablation `no_ema_evolution`: ΔAcc = +0.0018, Holm p = 1.0
- 10-Seed Ablation `no_outlet_dedup`: ΔAcc = +0.0000, Holm p = 1.0
- 10-Seed Ablation `no_syndication_det`: ΔAcc = +0.0109, Holm p = 0.3125
- 10-Seed Ablation `no_confidence_weight`: ΔAcc = +0.0054, Holm p = 1.0
- 10-Seed Ablation `no_recovery`: ΔAcc = +0.0109, Holm p = 1.0
- Clustering `incremental_adaptive_vs_umap_hdbscan_bcubed_f1`: Event-Clustered ΔB3-F1 = +0.1488, Holm p = 0.304
- Clustering `incremental_adaptive_vs_agglomerative_bcubed_f1`: Event-Clustered ΔB3-F1 = +0.0131, Holm p = 0.752
- Impact `lexicon_entity_vs_full`: Clustered ΔMacro-F1 = -0.0018, Holm p = 1.0
- Impact `lexicon_entity_vs_sup_full`: Clustered ΔMacro-F1 = +0.1666, Holm p = 0.374
- Impact `lexicon_entity_vs_sup_entity`: Clustered ΔMacro-F1 = +0.2124, Holm p = 0.168
- Entity Guarded vs Unguarded: exact McNemar p = 1.0 (only 1 discordant articles)
- Error Propagation `A_oracle` vs `B_pred_clusters`: Event-Clustered ΔRecall = +0.1250, Holm p = 0.247
