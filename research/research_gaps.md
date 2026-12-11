# Research Gaps & Literature Positioning for Sacred Consensus

This document analyzes the theoretical, algorithmic, and empirical gaps separating the current `hindi-osint-pipeline` prototype from a publishable research contribution centered on **Sacred Consensus**.

---

## 1. Literature Positioning (Do Not Reinvent Without Grounding)

The Sacred Consensus problem sits at the intersection of **Truth Discovery (TD)**, **Crowdsourced Label Aggregation**, and **Narrative/Stance Consensus in Multilingual News**:

- **Classical Iterative Truth Discovery:**
  - **Dawid & Skene (1979):** EM estimation of latent categorical truths and per-source confusion matrices; captures systematic polarity flips or bias, but assumes stationary, independent sources and batch access.
  - **TruthFinder (Yin et al., 2007):** Bayesian iterative truth and trustworthiness estimation with heuristic influence damping for inter-source implication/copying.
  - **CRH (Li et al., 2014):** Optimization-based conflict resolution minimizing weighted loss across heterogeneous data types (categorical + continuous).
  - **CATD (Li et al., 2015):** Confidence-aware truth discovery using chi-squared confidence intervals to avoid over-trusting or over-penalizing long-tail (low-claim-count) sources.
- **Source Dependency & Copying Detection:**
  - **Accu / AccuCopy (Dong et al., 2009 / Berti-Equille et al.):** Explicitly models pairwise copying probabilities between sources using shared false-value/overlap likelihoods so copied claims do not multiply voting power.
- **Temporal & Streaming Truth Discovery:**
  - Online/streaming TD and HMM-based dynamic truth/reliability models handle time-varying source quality, cold-start priors (e.g., Beta-Bernoulli / Dirichlet priors), and adversarial/Sybil robustness.

**Where existing methods fall short for Hindi OSINT entity-impact analysis:**
Standard TD assumes factual, single-truth claims (e.g., flight arrival times, capitals, numerical sensor readings). In contrast, **entity-level impact in news media** involves:
1. **Noisy upstream NLP observations** (imperfect NER/NLI confidences rather than direct discrete reports).
2. **Legitimate contested narratives** (`mixed` ground truth, where disagreement is signal rather than source error).
3. **Textual syndication & semantic copying** observable directly in article embeddings/n-grams (not only via label co-occurrence).
4. **Non-stationary adversarial behavior** (sensationalist spin, sudden corruption, rehabilitation) in an online news stream.

Sacred Consensus must therefore be formulated and benchmarked *against* Dawid-Skene, TruthFinder, CRH, CATD, and AccuCopy-style baselines rather than only unweighted majority vote.

---

## 2. Gaps Across the 7 Core Research Conditions

| # | Research Condition | Current Behavior in `consensus/aggregate.py` | Specific Research Gap |
|---|---|---|---|
| **1** | **Syndicated & duplicated news reporting** | Only exact `SHA-256(cleaned_text)` dedup in `clean.py`. Near-duplicate wire stories (PTI/ANI/IANS) from multiple outlets receive full independent votes. | Missing **text-level syndication clustering & copy discounting** (e.g., Jaccard/MinHash + embedding similarity + publication timestamp precedence to decay downstream copies within an event). |
| **2** | **Correlated reporting across multiple outlets** | Sources assumed conditionally independent. Outlets under shared ownership or habitual co-reporting echo each other and inflate `S_sacred`. | Missing **empirical source correlation / dependency estimation** (cross-event residual/agreement graph or effective-sample-size discounting $w_i^{\text{eff}}$ via graph centrality / correlation matrix inversion). |
| **3** | **Adversarial or sensationalist sources** | Binary block at $t < 0.40$; `alignment = clip(1 - dev, 0, 1)` saturates for `dev >= 1.0`; 3 low-trust/new outlets ($0.50 \times 3$) outweigh 1 authenticated outlet ($0.85$); no distinction between noise and systematic inversion/sensationalism. | Missing **confusion-aware / bias-aware trust** (distinguishing random error vs. polarity-inverted adversary vs. extreme-confidence sensationalist), **super-linear or convex trust mapping** ($w \propto t^\gamma$ or log-odds), and **Byzantine/collusion resistance**. |
| **4** | **Minority reporting & genuine source disagreement** | Any outlet deviating from `S_sacred` on $N_{\text{outlets}} \ge 2$ loses trust—even when `consensus_label == "mixed"` or $D$ is high. Authentic minority scoops are penalized as drift. | Missing **uncertainty-gated trust updates** (attenuating trust penalties by $(1 - D_{\text{weighted}})$ or posterior entropy so genuinely contested events preserve credibility of dissenting outlets) and **trust-weighted / polarity-aware disagreement** metrics. |
| **5** | **Cold-start sources** | Flat `DEFAULT_TRUST = 0.50` regardless of `total_claims = 0` vs `100`. No epistemic uncertainty interval; vulnerable to Sybil spawning. | Missing **Bayesian Beta/Dirichlet credibility priors** with effective-sample-size shrinkage (e.g., conservative voting weight capped by lower confidence bound $\mu - \lambda\sigma$ until sufficient corroborated claims accumulate). |
| **6** | **Sudden source corruption and recovery** | One-way trapdoor: `ingestion/common.py` quarantines `blocked` outlets (`status="quarantined"`), preventing any future observations. Also, EMA $\alpha=0.15$ lags ~5 events before flagging sudden corruption from `trust=0.90`. | Missing **decoupled observation vs. weight gating** (quarantined sources must still be scored in shadow/probation mode with $w=0$ to allow measurable recovery), plus **adaptive change-point / CUSUM / Page-Hinkley or variable-$\alpha$ forgetting** to react rapidly to sudden regime shifts. |
| **7** | **Temporal changes in source reliability** | Event-count EMA ($\alpha=0.15$) ignores inter-arrival time $\Delta t$. `process_batch()` replays from `t=0` and wipes `SourceProfile` every run. | Missing **continuous-time exponential decay** ($\lambda^{\Delta t}$ toward prior $\tau_0$), **stateful online streaming updates** (without erasing history or human overrides), and **temporal evaluation protocols** (prequential / online-step accuracy). |

---

## 3. Upstream NLP & OSINT Pipeline Gaps

Even a mathematically sound consensus layer will be bottlenecked if upstream measurements are biased or mis-aligned:

1. **Cross-Lingual NLI Calibration & Entity Targeting (`impact/classify.py`):**
   - Hypothesis template mixes Hindi frame with English `canonical_name` (`"इस घटना का Reserve Bank of India पर ... प्रभाव है।"`). Needs native Hindi canonical phrasing + entity-centered context windows (sentence/paragraph around entity mention) + temperature/confidence calibration (ECE / Brier score evaluation).
2. **Post-Level vs. Event-Level Entity Linking (`entities/extract.py`):**
   - Entities are currently linked at the *event* level (`event_entities`), forcing NLI inference on posts in the same event that never mention that entity. Linking should track `(post_id, entity_id)` presence alongside event membership.
3. **Temporal Event Clustering (`clustering/cluster.py`):**
   - Lacks time-window gating (e.g., sliding 7–14 day horizon), causing recurring news events across months to merge into one cluster. Also discards 1–2 article breaking events (`min_cluster_size=3`), preventing cold-start and minority-report analysis.
4. **Canonical Schema Identity (`db/models.py`):**
   - `EventEntityImpact` must reference `post_id` (or enforce unique `source_id`) so joins to `RawPost` are lossless and 1-to-1, and outlet normalization should canonicalize syndication/domain aliases (`hindi.news18.com` vs `news18.com`, Google News RSS wrapper URLs).

---

## 4. Scientific Validation & Benchmark Gaps

To support claims in an academic paper (e.g., EMNLP / ACL / WWW / CIKM / TIST style venue):

1. **Annotated Real-World Hindi Multi-Source Benchmark:**
   - Need an expert-annotated corpus of real Hindi news events across multiple outlets (covering political, economic, regulatory, and market entities), with dual-annotator inter-annotator agreement (Cohen's $\kappa$ / Krippendorff's $\alpha$) at both **per-article impact** and **event-level consensus** (including an explicit `mixed` / genuinely contested class).
2. **Controlled Synthetic Stress-Test Suite (The 7 Regimes):**
   - Need a parameterized, seeded synthetic benchmark generator isolating each of the 7 target regimes (syndication, correlation, adversarial spin/Sybil, minority truth/genuine disagreement, cold-start, sudden corruption & recovery, non-stationary drift) plus combinations.
3. **Rigorous Baselines:**
   - Unweighted Majority Vote, Confidence-Weighted Vote, Dawid-Skene (EM), TruthFinder, CRH, CATD, AccuCopy-style correlation discounting, and Oracle Upper Bound.
4. **Comprehensive Metrics & Statistical Rigor:**
   - Consensus classification: Accuracy, Macro-F1, Weighted-F1, Ordinal/Signed MAE & RMSE, Brier/ECE calibration.
   - Source trust estimation: Kendall's $\tau$ / Spearman's $\rho$ rank correlation with true latent reliability, AUROC/AUPRC for adversary detection, Time-to-Detect (TTD) corruption, Time-to-Recover (TTR) after rehabilitation, False Quarantine Rate (FQR) on minority truth-tellers.
   - Multi-seed runs with 95% bootstrap confidence intervals and paired significance tests (McNemar's test / Wilcoxon signed-rank).
5. **Strict Separation of Research & Production Code:**
   - Currently `consensus/evaluate_ablation.py` and `consensus/benchmark_events.json` live inside the production `consensus/` package. All datasets, simulators, baselines, ablations, and plotting/reporting scripts must live in an isolated `research/` (or `experiments/`) workspace that imports stable library interfaces without mutating production DBs or production configs.
