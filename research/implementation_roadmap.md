# Implementation Roadmap: Validated Sacred Consensus Research System

This roadmap transforms `hindi-osint-pipeline` into a reproducible, publication-grade research system for **Sacred Consensus**, structured in dependency order with strict separation between **research/evaluation code** (`research/`) and **production pipeline code** (`ingestion/`, `preprocessing/`, `clustering/`, `entities/`, `impact/`, `consensus/`, `api/`).

---

## Architecture Principle: Research vs. Production Separation

- **Production modules** (`consensus/`, `impact/`, `entities/`, `clustering/`, `db/`, `api/`) expose pure, deterministic, model/DB-decoupled algorithmic primitives plus clean batch jobs.
- **Research workspace** (`research/`) houses:
  - `research/datasets/` — versioned benchmark schemas, synthetic regime generators, annotation guidelines, and real Hindi multi-source splits (train/dev/test).
  - `research/baselines/` — faithful implementations of Majority Vote, Confidence-Weighted Vote, Dawid-Skene, TruthFinder, CRH, CATD, and AccuCopy-style dependency discounting.
  - `research/sacred_v2/` — experimental mathematical variants, ablations, and hyperparameter sensitivity studies before promoting validated algorithms into `consensus/aggregate.py`.
  - `research/experiments/` — deterministic, config-driven experiment runners logging seeds, git SHA, model revisions, metrics, bootstrap CIs, and significance tests to `research/results/`.

---

## Prioritized Implementation Plan & Dependencies

### Phase 0: Reproducibility & Data-Integrity Foundations (Prerequisite for All Work)
**Dependencies:** None (blocks reliable experiments and clean production runs).

1. **Pin Environment & Model Provenance:**
   - Pin `youtube-transcript-api` to an exact version in `requirements.txt`.
   - Set `DetectorFactory.seed = 0` in `preprocessing/clean.py`.
   - Externalize HuggingFace model revision hashes (`NER_MODEL_REVISION`, `NLI_MODEL_REVISION`, `EMBED_MODEL_REVISION`) and global RNG seeds.
   - Remove or document `clustering/embeddings.npz` provenance; validate `cleaned_text_hash` whenever loading cached embeddings.
2. **Fix Schema & Join Integrity (`db/models.py` + Alembic migration):**
   - Add `post_id` (FK to `raw_posts.post_id`) to `EventEntityImpact` (or enforce `source_id` uniqueness / canonical `(event_id, entity_id, post_id)` keying) to eliminate row fan-out in `consensus/aggregate.py`, `api/main.py`, and `alerts/notify.py`.
   - Unify event timestamp resolution (`COALESCE(published_at, event.created_at)`) into a shared helper used identically by `aggregate.py`, `api/main.py`, and `alerts/notify.py`.
   - Close DB sessions cleanly on early returns in `entities/extract.py` and `impact/classify.py`.
   - Preserve manual `SourceProfile` overrides (`manual_override` flag or separate governance table) instead of wiping them in `consensus/aggregate.py`.
3. **Decouple Quarantine Observation from Voting (`ingestion/common.py`):**
   - Allow `blocked` outlets to be processed into `EventEntityImpact` in **shadow/probation mode** (carrying `weight = 0.0` in consensus) rather than dropping them as `"quarantined"` at ingestion—enabling empirical evaluation of source recovery.
4. **Tests:** Integration tests on an ephemeral DB (SQLite/test Postgres) verifying zero row fan-out on duplicate `source_id`, identical timestamp ordering across `aggregate.py` and `api/main.py`, session cleanup, and shadow-mode probation.

---

### Phase 1: Literature Baselines & Evaluation Harness (`research/`)
**Dependencies:** Phase 0 (seed/config discipline).

1. **Standardized Consensus Evaluation Interface:**
   - Define a unified input/output contract for all aggregators: stream of `(event_id, entity_id, timestamp, claims=[(outlet, label, conf, text_embedding_or_hash, ...)]) -> (consensus_label, sacred_score, disagreement, source_trust_state)`.
2. **Implement Literature Baselines (`research/baselines/`):**
   - `majority_vote.py` (unweighted & confidence-weighted, with calibrated `"mixed"` baseline threshold so accuracy comparisons are symmetric).
   - `dawid_skene.py` (EM confusion matrix + online/windowed variant).
   - `truth_finder.py` (Yin et al. iterative Bayesian truth & trustworthiness).
   - `crh.py` (Li et al. optimization-based conflict resolution).
   - `catd.py` (Li et al. chi-squared confidence-aware truth discovery for long-tail/cold-start).
   - `accucopy.py` (Dong et al. source copying/dependency discounting).
3. **Evaluation Metrics & Statistical Suite (`research/experiments/metrics.py`):**
   - Classification: Accuracy, Macro-F1, Weighted-F1, Per-class F1 (including `mixed`).
   - Continuous / Calibration: Signed MAE/RMSE, ECE, Brier score.
   - Source Trust & Robustness: Spearman $\rho$ / Kendall $\tau$ vs. latent source reliability, Adversary Detection AUROC/AUPRC, Time-to-Detect (TTD) sudden corruption, Time-to-Recover (TTR), False Quarantine Rate (FQR) on minority truth-tellers.
   - Paired bootstrap 95% CIs + McNemar / Wilcoxon tests across seeds.
4. **Tests:** Unit tests verifying baseline convergence, exact probability simplex properties, and metric edge cases.

---

### Phase 2: Synthetic 7-Regime Stress-Test Benchmark (`research/datasets/`)
**Dependencies:** Phase 1 (evaluation interface & metrics).

Build a parameterized, seeded synthetic benchmark generator (`research/datasets/synthetic_benchmark.py`) with **disjoint calibration (dev) and test splits** covering all 7 target regimes independently and in combination:
1. **Regime 1 — Syndication & Duplication:** Clusters of near-duplicate/copied claims with staggered timestamps and shared errors.
2. **Regime 2 — Correlated Reporting:** Latent outlet blocs (e.g., shared editorial bias or conglomerate correlation $\rho \in [0.3, 0.9]$) vs. independent outlets.
3. **Regime 3 — Adversarial & Sensationalist Sources:** (a) Always-inverted spin, (b) extreme-confidence sensationalism, (c) strategic sleepers (accurate for $K$ events, then flip), (d) coordinated Sybil bursts.
4. **Regime 4 — Minority Reporting & Genuine Disagreement:** True `mixed` events (legitimate 50/50 or 3-way splits) interleaved with minority-truth events where 1–2 reliable outlets contradict a mistaken majority.
5. **Regime 5 — Cold-Start Sources:** Long-tail outlets entering late with 1–5 total claims (both honest and adversarial).
6. **Regime 6 — Sudden Corruption & Recovery:** Step-function drops from reliability $0.9 \to 0.1$ and step-function rehabilitation $0.1 \to 0.85$.
7. **Regime 7 — Temporal Reliability Drift:** Smooth sinusoidal or monotonic degradation/improvement across irregular inter-arrival times $\Delta t$.

**Tests:** Deterministic seed reproducibility tests and regime invariant checks (verifying generated distributions match target corruption rates and correlations).

---

### Phase 3: Sacred Consensus v2 — Algorithmic Formulation & Ablation (`research/sacred_v2/` -> `consensus/`)
**Dependencies:** Phases 1 & 2.

Design, mathematically analyze, and ablate **Sacred Consensus v2** components against all 7 regimes on the **dev** split only (locking hyperparameters before touching the test split):

1. **Syndication & Correlation Discounting (Regimes 1 & 2):**
   - *Within-event syndication weighting:* Compute pairwise textual/embedding similarity among articles in the same event; group near-duplicates ($\cos \ge \tau_{\text{dup}}$) and decay redundant copies by $1 / m_{\text{cluster}}$ or temporal precedence factor.
   - *Cross-event dependency estimation:* Maintain an online exponentially weighted agreement/residual correlation matrix $R_{ab}$ between outlets (controlling for event truth) and apply effective-sample-size discounting $w_i^{\text{eff}} = w_i / \left(1 + \sum_{j \ne i} \max(0, \hat{c}_{ij})\right)$ inspired by AccuCopy/eigen-central discounting.
2. **Bayesian Reliability + Uncertainty-Aware Cold-Start (Regimes 3 & 5):**
   - Replace point scalar `trust` with a Beta posterior $\text{Beta}(\alpha_o, \beta_o)$ (or normal-precision model), yielding posterior mean $\mu_o = \frac{\alpha_o}{\alpha_o + \beta_o}$ and epistemic uncertainty $\sigma_o$.
   - Use conservative lower confidence bound (LCB) weighting $w_o = \max(0, \mu_o - \lambda \sigma_o)^\gamma$ so cold-start / Sybil sources start with guarded influence until validated by corroborated claims (preventing 3 new sources from outvoting 1 veteran).
   - Separate **confidence-label consistency** (penalizing uncalibrated sensationalism when extreme confidence contradicts consensus) from **label accuracy**.
3. **Disagreement-Gated & Polarity-Consistent Consensus (Regime 4):**
   - Compute **trust-weighted, polarity-aware disagreement** $D_w$ (incorporating ordinal distance between `positive`/`neutral`/`negative` alongside weighted Shannon entropy).
   - Align `consensus_label` and `sacred_score` under a unified continuous/probabilistic decision rule.
   - Gate source reliability updates by $(1 - D_w)$ (and/or posterior consensus margin) so sources are **not penalized for dissenting on genuinely contested (`mixed`) events**, dramatically lowering False Quarantine Rate (FQR) on minority reporters.
4. **Continuous-Time Decay & Change-Point Detection for Corruption/Recovery (Regimes 6 & 7):**
   - Apply continuous-time prior shrinkage between claims: $\alpha_o \leftarrow \alpha_0 + (\alpha_o - \alpha_0) e^{-\Delta t / \tau_{\text{half}}}$, $\beta_o \leftarrow \beta_0 + (\beta_o - \beta_0) e^{-\Delta t / \tau_{\text{half}}}$.
   - Add an online **Page-Hinkley / CUSUM** or **Bayesian Online Change-Point / adaptive forgetting factor** trigger: when recent residuals spike sharply, temporarily boost the forgetting rate so sudden corruption is detected in 1–2 events rather than 5+, and likewise allow `blocked` sources in shadow/probation mode ($w=0$) to recover once sustained alignment returns.
5. **One-Article-One-Update Rule:**
   - Aggregate per-article residual across entities before updating outlet reliability once per `(event, outlet)` (or weight inversely by entities per article) to eliminate multi-entity amplification bias.

**Tests:** Comprehensive unit tests for every mathematical invariant (convexity/bounds, syndication invariance under $k$-duplication, cold-start LCB monotonicity, disagreement-gated zero-penalty on maximal splits, Page-Hinkley detection latency, time-decay limit behavior).

---

### Phase 4: Upstream Hindi NLP Improvements (`clustering/`, `entities/`, `impact/`)
**Dependencies:** Phase 0; can run in parallel with Phases 2–3.

1. **Temporal Event Windowing & Small-Cluster Support (`clustering/cluster.py`):**
   - Enforce a configurable temporal proximity gate (e.g., $\pm \Delta T$ days) when assigning to existing centroids so recurring topics across months do not merge.
   - Allow 1–2 article breaking events (singleton/pair fallback clustering via similarity graph or agglomerative threshold) so minority and cold-start reporting are not silently discarded by `HDBSCAN(min_cluster_size=3)`.
   - Re-normalize centroids and update `representative_text` on incremental updates.
2. **Post-Level Entity Linking & Hindi Morphological Normalization (`entities/extract.py`):**
   - Store `(post_id, entity_id)` alongside `(event_id, entity_id)` so NLI runs only on articles that mention (or semantically reference) the entity.
   - Sort fallback substring matching longest-first and add Hindi suffix/inflection handling; audit `discovered_candidates.json` to expand `entity_dict.json`.
3. **Entity-Contextualized Hindi NLI & Calibration (`impact/classify.py`):**
   - Replace English `canonical_name` in the Hindi hypothesis template with a Hindi canonical alias (`"इस घटना का {hindi_entity_name} पर {} प्रभाव है।"`).
   - Extract entity-centered context windows (target sentence $\pm 1$ neighboring sentences) rather than truncating 4,000-char articles at 512 tokens.
   - Persist full class probability vector `(p_pos, p_neg, p_neu)` and calibrated continuous score `P(pos) - P(neg)`, and evaluate temperature scaling on a held-out Hindi NLI validation set.

**Tests:** Unit + model-mocked tests for temporal gating, singleton cluster retention, post-level entity scoping, Hindi hypothesis selection, and probability persistence.

---

### Phase 5: Real-World Annotated Hindi OSINT Dataset & End-to-End Evaluation (`research/`)
**Dependencies:** Phases 1, 3, and 4.

1. **Corpus Collection & Stratification:**
   - Collect a reproducible, timestamped snapshot of Hindi news articles across diverse outlets (mainstream national, regional Hindi, business, official PIB/RBI, and lower-credibility/sensationalist sources) using the existing connectors (`news_rss`, `gdelt_api`, `official_blogs`).
2. **Annotation Protocol & IAA:**
   - Write an annotation codebook in `research/datasets/annotation_protocol.md` defining:
     - Event cluster verification.
     - Per-article entity impact label (`positive`, `negative`, `neutral`, `mixed`).
     - Event-level ground-truth consensus (`positive`, `negative`, `neutral`, `mixed` for genuinely contested events).
   - Dual-annotate a target subset (e.g., 150–300 multi-source events, ~1,000+ article-entity judgments) and report inter-annotator agreement (Cohen's $\kappa$ / Krippendorff's $\alpha$).
3. **End-to-End & Oracle-Input Experiments:**
   - Evaluate Sacred Consensus v2 vs. all baselines under both:
     - **Clean/Human-annotated per-article inputs** (isolating consensus & trust aggregation quality).
     - **Noisy upstream pipeline inputs** (measuring robustness to real IndicNER + mDeBERTa + clustering errors).
   - Run full ablation matrix (removing each v2 component one at a time across the 7 regimes) and hyperparameter sensitivity plots.

---

### Phase 6: Publication Packaging & Production Promotion
**Dependencies:** Phase 5.

1. **Promote Validated Sacred Consensus v2 to `consensus/aggregate.py`:**
   - Update `consensus/aggregate.py`, `api/main.py`, `alerts/notify.py`, and `dashboard/app.py` to share a single consensus/timeline service module without code duplication.
   - Remove legacy `consensus/benchmark_events.json` / `evaluate_ablation.py` bias or replace CI smoke benchmark with non-overfit regression checks.
2. **Reproducible Paper Artifacts (`research/results/`):**
   - Single command (`python -m research.experiments.run_all --config ...`) regenerating all tables, learning/drift curves, ablation tables, and statistical significance reports with fixed seeds and logged metadata.
3. **Documentation Sync:**
   - Update `docs/architecture.md`, `README.md`, and model/data cards with exact assumptions, limitations, ethics/bias considerations (e.g., risks of automated outlet blacklisting), and reproducible replication instructions.

---

## Dependency Graph Summary

```text
Phase 0 (Reproducibility, DB Integrity, Shadow Probation)
   ├──► Phase 1 (Literature Baselines & Metrics Suite)
   │       └──► Phase 2 (Synthetic 7-Regime Benchmark: Dev/Test)
   │               └──► Phase 3 (Sacred Consensus v2 & Ablations) ──┐
   └──► Phase 4 (Temporal Clustering, Post-NER, Hindi NLI) ─────────┼──► Phase 5 (Real Hindi Corpus & E2E Validation)
                                                                    │         │
                                                                    └─────────▼
                                                                        Phase 6 (Promotion & Paper Artifacts)
```
