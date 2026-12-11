# Beyond Majority Voting: Robust Multi-Source Consensus and Temporal Narrative Disagreement Analysis for Hindi OSINT

**Target Domain:** Multilingual Open-Source Intelligence (OSINT), Truth Discovery, and Computational Media Analysis  
**Repository Artifacts:** [`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py), [`research/sacred_consensus_formalization.md`](file:///d:/Projects/ERI/OSINT/research/sacred_consensus_formalization.md), [`research/results/statistical_validation_report.md`](file:///d:/Projects/ERI/OSINT/research/results/statistical_validation_report.md)

---

## 1. Abstract

In automated open-source intelligence (OSINT) over Hindi and Hindi–English code-mixed news media, aggregating entity-level impact assessments via unweighted majority voting fails systematically under three structural conditions: (1) cross-outlet news agency syndication that turns single wire dispatches into illusory multi-source majorities, (2) correlated editorial blocs and high-confidence adversarial framing, and (3) genuine editorial polarization where opposing perspectives (`mixed` consensus) are erased by scalar averaging or binary tie-breaking. We investigate **Sacred Consensus**, a trust-weighted, entity-level multi-source aggregation framework combining URL-independent outlet canonicalization, hybrid MinHash/TF-IDF syndication discounting, chronological event-level Exponential Moving Average (EMA) source reliability updates, normalized Shannon disagreement entropy, and automated quarantine gating—alongside a mathematically refined candidate formulation (**SC-v2**) incorporating Beta Lower Confidence Bound (LCB) cold-start shrinkage, continuous belief vectors, uncertainty-gated updates, CUSUM regime-change detection, and shadow probation recovery.

We evaluate the system across a newly collected real-world Hindi/code-mixed news corpus (`593` kept articles across `479` candidate events and `85` multi-article clusters), human-curated benchmarks for deduplication, event clustering, entity extraction, 4-class impact classification, real-world case studies, end-to-end error propagation, controlled synthetic adversarial stress regimes, and a cross-experiment statistical validation audit using event/article-clustered block bootstrap ($B = 2000$), exact two-sided McNemar tests, and Holm–Bonferroni correction across $K = 10$ seeds. Under controlled multi-seed synthetic benchmarks, `SC-v1` outperforms five established baselines—Majority Voting, Confidence-Weighted Voting, Dawid–Skene, TruthFinder, and CRH—by `+0.558` to `+0.567` accuracy under syndicated flooding (Holm $p = 0.0098$, Cohen's $d \in [+9.92, +11.14]$) and `+0.103` to `+0.778` against four baselines under adversarial sensationalism (Holm $p = 0.0098$), while `SC-v2` raises accuracy on genuinely contested `mixed` events by `+0.378` to `+0.414` (Holm $p = 0.0098$). Crucially, our audit also documents key negative and boundary results: (i) `SC-v1` exhibits significant degradation (`0.300 ± 0.073`, $-0.158$ vs. majority voting, Holm $p = 0.0098$) when truth-telling outlets form a minority against non-copied majority blocs; (ii) on our small `24`-event real curated benchmark, `SC-v1` achieves `1.0000` accuracy vs. `0.7083–0.9167` for baselines, yet differences are not statistically significant after Holm–Bonferroni correction ($p \in [0.0781, 0.5000]$); (iii) leave-one-out ablations across $10$ seeds show statistically significant contributions only from adaptive trust ($\Delta = +0.353$, $p = 0.0156$), disagreement entropy ($\Delta = +0.073$, $p = 0.0156$), and quarantine ($\Delta = +0.035$, $p = 0.0469$); and (iv) end-to-end error propagation proves that deployable full-pipeline consensus (`F1 = 0.1087`) is currently bottlenecked by upstream impact classification (`A -> D` loss `+0.7917` F1) and out-of-vocabulary entity misses (`A -> C` loss `+0.6327` F1) rather than the consensus layer itself. Transformer-based NLI/NER/SBERT evaluations and dual-annotator inter-annotator agreement remain **pending** due to offline dependency version locks (`huggingface-hub==1.33.0` vs. `transformers`) and single-curator resource constraints.

---

## 2. Introduction

Monitoring geopolitical, macroeconomic, and civic developments across Indian regional media requires extracting not merely document-level sentiment, but fine-grained **entity-level reported impact**—determining whether a given event frames entities such as *Reserve Bank of India*, *Sensex*, *Gold*, or political actors positively, negatively, neutrally, or with genuine multi-perspective contestation (`mixed`). While automated Natural Language Processing (NLP) pipelines routinely extract noisy per-article predictions, production OSINT dashboards often aggregate multi-outlet coverage through unweighted majority voting or raw arithmetic averaging.

Real Hindi and Hindi–English code-mixed news streams invalidate the implicit assumptions behind naive voting:
1. **Syndicated and duplicated news reporting:** Wire agencies (e.g., PTI, ANI, IANS) distribute near-identical Hindi and bilingual leads republished across dozens of portals with lightly rewritten headlines or mobile/AMP URL variants, multiplying one editorial claim into an apparent majority.
2. **Correlated reporting across outlets:** Editorial outlets sharing syndication partnerships or ideological framing produce non-verbatim paraphrases that violate source independence.
3. **Adversarial or sensationalist sources:** Unreliable outlets emit extreme-confidence claims that distort uncalibrated confidence-weighted averages.
4. **Minority reporting and genuine source disagreement:** High-stakes policy and market events frequently elicit legitimate contradictory framing (e.g., rising gold demand benefiting bullion holders while hurting equity benchmarks). Collapsing such disagreement into a single polarity misrepresents reality and risks unfairly penalizing dissenting truth-tellers as "outlier drift."
5. **Cold-start sources:** Unseen domains entering a streaming pipeline lack prior reliability history and can be weaponized via low-cost domain spawning (Sybil amplification) if initialized with high voting mass.
6. **Sudden source corruption and recovery:** A historically credible outlet may undergo sudden editorial compromise, requiring rapid down-weighting; conversely, a penalized outlet that resumes accurate reporting should possess a principled rehabilitation path rather than permanent absorption.
7. **Temporal changes in source reliability:** Static batch estimators ignore event ordering and inter-event temporal decay.

To study these seven conditions rigorously without misrepresenting engineering heuristics as validated science, we audit, refine, formalize, and empirically stress-test the **Sacred Consensus** framework built atop an end-to-end Hindi OSINT pipeline. We address four core research questions:
- **RQ1:** What mathematical flaws and operational instabilities arise in Heuristic EMA-based truth discovery (`SC-v1`), and how can they be formally diagnosed and resolved (`SC-v2`)?
- **RQ2:** How does Sacred Consensus compare against classical truth discovery algorithms (Majority Voting, Confidence-Weighted Voting, Dawid–Skene, TruthFinder, CRH) across real curated events and isolated adversarial regimes when controlling for intra-event correlation?
- **RQ3:** Which individual architectural components (adaptive trust, syndication discounting, disagreement entropy, quarantine, recovery, Criticality Index) contribute statistically supported performance gains vs. negligible or fragile trade-offs?
- **RQ4:** To what extent do upstream clustering, entity extraction, and impact classification errors propagate through adaptive consensus and trust states in a deployable Hindi OSINT pipeline?

**Contributions.** Our completed contributions are bounded strictly to what was implemented, audited, and statistically tested:
- **Algorithmic & Architectural Stabilization:** Chronological event-level source trust updates guaranteeing exact entity-order invariance; URL-independent canonical outlet normalization (`normalize_outlet_identity`); hybrid MinHash + TF-IDF body-guarded syndication discounting; entity-conditioned sentence window extraction; and reproducible seeded inference across `hindi-osint-pipeline`.
- **Mathematical Formalization & Critique:** Formal specification of all 10 components of `SC-v1`, including proofs of a **Label–Score Sign Contradiction (Theorem 1)**, a **Bipolar Contestation Threshold Paradox** ($D = 0.6309 < 0.65$), an **Ingestion Trapdoor Absorbing Quarantine**, and **Echo-Chamber Capture (Proposition 1)**—motivating a candidate `SC-v2` reformulation.
- **Reproducible Corpus & Multi-Task Benchmarks:** A newly collected corpus of `593` real Hindi and code-mixed news articles across `479` candidate events (`85` multi-article) with provenance tracking (`COMPLETE`), paired with human-curated task gold splits, real-world case studies, and an interactive Streamlit research demonstration interface (`dashboard/app.py`).
- **Rigorous Statistical Validation:** A multi-seed ($K = 10$), cluster-bootstrapped ($B = 2000$), Holm–Bonferroni corrected audit distinguishing statistically significant improvements from underpowered, negative, and non-contributing results.

---

## 3. Problem Formulation

Let $\mathcal{E} = (e_1, e_2, \dots, e_T)$ denote a chronologically ordered sequence of clustered news events with timestamps $\tau_{e_1} \le \tau_{e_2} \le \dots \le \tau_{e_T}$. Each event $e$ comprises a cluster of news articles associated with a set of resolved canonical entities $\mathcal{K}_e \subseteq \mathcal{K}$ and published across a universe of canonicalized media outlets $\mathcal{O}$.

For an event–entity pair $(e, k)$ with $k \in \mathcal{K}_e$, upstream NLP processing extracts raw article-level observations:
$$X_{e,k} = \big\{ (u_r, o_r, y_r, c_r, x_r, \tau_r) \big\}_{r=1}^{R_{e,k}},$$
where $u_r$ is the unique article identifier (`post_id`), $o_r = \phi_{\text{out}}(u_r, \text{outlet}_r) \in \mathcal{O}$ is the URL-independent canonical publisher identity, $y_r \in \mathcal{Y}_3 = \{\text{positive}, \text{negative}, \text{neutral}\}$ (or 4-class framing $\mathcal{Y}_4 = \mathcal{Y}_3 \cup \{\text{mixed}\}$) is the predicted framing label, $c_r \in [0, 1]$ is model confidence, $x_r$ is cleaned Hindi/code-mixed article text, and $\tau_r$ is publication time.

At event step $e$, a consensus model $\mathcal{M}$ maintains an internal outlet reliability state vector $\mathbf{t}^{(e-1)} = \{t_o^{(e-1)}\}_{o \in \mathcal{O}}$ and produces four outputs per target $(e, k)$ plus updated outlet trust:
1. **Entity-Level Consensus Classification:** $\hat{y}_{e,k} \in \mathcal{Y}_4 \cup \{\text{unverified}\}$ capturing overall outlet framing, explicitly distinguishing unipolar impact, neutrality, and multi-perspective contestation (`mixed`).
2. **Signed Narrative Impact Score:** $S_{e,k} \in [-1.0, +1.0]$ tracking magnitude and polarity evolution across time.
3. **Normalized Disagreement Entropy:** $D_{e,k} \in [0.0, 1.0]$ quantifying framing divergence across independent sources. Importantly, $\hat{y}_{e,k}$ and $D_{e,k}$ represent *media framing divergence*, not objective factual ground truth.
4. **Updated Source Reliability & Governance State:** $\mathbf{t}^{(e)}$ mapping each outlet $o \in \mathcal{O}$ to trust $t_o^{(e)} \in [0, 1]$ and governance status (`authenticated`, `watchlist`, or `blocked`), plus entity-level **Situation Criticality Index** ($\text{SCI}_k \in [0, 1]$).

---

## 4. Related Work

**Truth Discovery and Crowdsourced Aggregation.** Inferring latent categorical or continuous truths alongside unknown source reliabilities originated in latent class observer error modeling via Expectation-Maximization by Dawid and Skene (1979). Web-scale *truth discovery* formalized mutual reinforcement between source trustworthiness and claim veracity through Bayesian heuristic propagation in TruthFinder (Yin et al., 2007; 2008), optimization-based conflict resolution across heterogeneous continuous/categorical data in CRH (Li et al., 2014), and confidence-interval regularization for long-tail sparse sources using $\chi^2$ bounds in CATD (Li et al., 2015). Related work by Dong et al. (2009) addressed source dependency and copying (`Accu`/`AccuCopy`) by inferring latent copy graphs from shared erroneous claims across sources, while sequential process monitoring via Cumulative Sum (CUSUM) charts provides principled detection of abrupt distributional shifts (Page, 1954).

**Genuine Gaps Relative to Classical Truth Discovery.** Classical truth discovery benchmarks predominantly evaluate unambiguous, stationary factual triples (e.g., book authorship, city populations, flight schedules). Three properties of Hindi OSINT entity-impact analysis violate those assumptions: (1) observations are produced by imperfect multilingual NLP models over noisy prose rather than direct database lookups; (2) genuine editorial contestation (`mixed`) is a valid first-class consensus state rather than label noise to be voted away; and (3) verbatim and lightly paraphrased news wire syndication is directly observable in article text before consensus inference via LSH/text similarity (Broder, 1997; Charikar, 2002) rather than requiring multi-event error co-occurrence alone.

**Multilingual News NLP, NLI Framing, and Evaluation.** Zero-shot classification via textual entailment hypotheses (Yin et al., 2019; Conneau et al., 2020; Laurer et al., 2024) enables flexible framing annotation without massive domain training sets, though modern neural encoders frequently suffer overconfidence miscalibration (Guo et al., 2017). For Indian languages, transformer models trained on Indic NER corpora such as Naamapadam / IndicNER (Mhaske et al., 2023) and distilled multilingual sentence embeddings (Reimers and Gurevych, 2020) support cross-lingual matching, though real-world code-mixed Hindi OSINT also relies heavily on domain concepts (indices, macro rates, sectors) often absent from standard `PER/ORG/LOC` schemas. For cluster evaluation, chance-corrected partitions (ARI, Hubert and Arabie, 1985), Normalized Mutual Information (NMI, Strehl and Ghosh, 2002), and mention-weighted $\text{B}^3$ precision/recall (Bagga and Baldwin, 1998) avoid link-level bias.

---

## 5. Dataset Construction and Annotation

### 5.1 Real-World Hindi & Code-Mixed News Corpus (`research_dataset/`)

Using a reproducible collection pipeline (`research/collect_dataset.py`) honoring publisher metadata and storing references alongside normalized text without bypassing paywalls or anti-bot gates, we collected and audited a research corpus over the temporal window **2026-10-16 to 2026-12-10** (manifest generated `2026-12-10T18:45:46+00:00`). Summary statistics from `research_dataset/metadata/dataset_statistics_report.md`:

- **Collection Volume & Filtering:** `656` raw records evaluated $\rightarrow$ **`593` kept articles** (`62` same-outlet near-duplicates skipped during cleaning; `0` exact duplicates skipped). All 4 collection quality gates passed (`status = COMPLETE`).
- **Language Breakdown (Kept Corpus):** `336` Devanagari Hindi (`hi_devanagari`, 56.7%) and `257` Hindi–English code-mixed (`hi_en_codemixed`, 43.3%).
- **Outlet & Connector Distribution:** `24` distinct sources spanning `589` `news_rss` articles and `4` `youtube_rss` items. Top contributors include `news18.com` (197), `aajtak.in` (133), `ndtv.com` (99), `bbc.com` (41), `prabhasakshi.com` (25), `abplive.com` (14), `pib.gov.in` (12), `amarujala.com` (11), `jagran.com` (11), `newsonair.gov.in` (10), `ddnews.gov.in` (9), `navbharatlive.com` (8), and `facebook.com` (7).
- **Syndication & Candidate Events:** `12` cross-outlet syndicated articles preserved across `6` syndication clusters; clustering yields **`479` candidate events** (`85` multi-article events targeting the `50–100` benchmark range, `31` multi-outlet events, `394` singletons, maximum event size `7`). Timestamp coverage is `0.9983` (`592` timestamped, `1` missing).

### 5.2 Task-Specific Annotated Benchmarks & Splits

Seven controlled evaluation benchmarks (kept strictly separated between real-world curated splits and synthetic stress generators) were constructed:

| Dataset Artifact | Domain / Source | Size & Composition | Split Structure | Task Evaluated |
|---|---|---|---|---|
| `event_clustering_gold.jsonl` | Real Hindi/code-mixed articles | `74` articles across `25` gold events | Leak-free: Dev `28` (`10` events) / Test `46` (`15` events) | Event clustering & temporal windows |
| `entity_benchmark_gold.jsonl` | Real Hindi/code-mixed articles | `28` articles (`141` gold mentions; `200`-entity dict) | Full diagnostic slice set | Entity extraction, resolution, OOV |
| `impact_4class_gold.jsonl` | Real `(article, entity)` pairs | `68` examples (`positive`, `negative`, `neutral`, `mixed`) | Article-disjoint: Train `28` / Dev `12` / Test `28` (`22` articles) | Entity-level framing classification |
| `end_to_end_gold.jsonl` | Real multi-outlet articles | `30` articles across `12` gold events (`24` targets) | End-to-end gold graph | Upstream-to-consensus error propagation |
| `dedup_benchmark.json` | Controlled Hindi news pairs | `26` pairs (`15` positive dup/paraphrase/synd, `11` hard neg) | Threshold evaluation | Near-duplicate & syndication detection |
| `consensus_real_curated.json` | Real & curated multi-outlet events | `24` `(event, entity)` events | Unsupervised online stream | Consensus vs. TD baselines |
| `case_studies_corpus.json` | Real collected multi-outlet events | `24` real articles (`3` events, Dec 7–10) | Chronological qualitative/quant audit | Case studies & unweighted comparison |

**Annotation Protocol and Pending IAA Disclosure:** All JSONL gold annotations conform to `research_dataset/annotations/annotation_schema.json` specifying 4-class framing labels, continuous intensity `[-1.0, 1.0]`, supporting evidence sentences, syndication flags, and cluster verdicts. Dual-annotator multi-rater adjudication was not conducted within the completed project scope; accordingly, **inter-annotator agreement (Cohen's $\kappa$ / Krippendorff's $\alpha$) is not reported and remains explicitly pending** multi-annotator staffing.

---

## 6. Proposed Methodology

### 6.1 Upstream Pipeline Reliability & Architectural Invariants

Before evaluating consensus aggregation, five systems defects in the initial prototype were eliminated:
1. **Event-Level Frozen-Weight EMA Updates (`aggregate_events_chronologically`):** The original prototype updated EMA trust after each `(event_id, entity_id)` row, causing entity-order dependence (since sequential EMA contractions are non-commutative) and giving $K$-entity articles $K\times$ trust leverage. Our refactored lifecycle processes events in strict chronological order $(\tau_e, \text{event\_id})$, snapshots a frozen weight map $w_o^{\text{pre}}$ per event, evaluates all entities symmetrically using exact floating-point summation (`math.fsum`), averages bounded alignments $\bar{a}_{e,o}$ across corroborated entities ($|\mathcal{O}_{e,k}^{\text{ind}}| \ge 2$), and executes **one** EMA update per corroborated `(outlet, event)`. Unit tests verify bit-exact invariance across arbitrary entity permutations.
2. **URL-Independent Outlet Normalization & Two-Tier Deduplication:** `normalize_outlet_identity()` decouples publisher identity from mobile/AMP/language subdomains (`m.`, `amp.`, `hindi.`) and aggregator URLs (`news.google.com`). `collapse_outlet_claims()` enforces at most one representative vote per canonical outlet per `(event_id, entity_id)`, while `preprocessing/clean.py` filters same-outlet near-duplicates (`62` skipped in our corpus) and preserves cross-outlet syndicated stories (`status="kept"`) weighted via `compute_syndication_factors()`. Using complete-linkage similarity (`hybrid_body_guard`), each syndication cluster $\mathcal{G}_g$ of size $m$ contributes factor $\gamma_{e,k,o} = 1/m$, so $m$ syndicated copies wield one effective independent vote.
3. **Entity-Conditioned Evidence Windows (`impact/evidence.py`):** Rather than passing truncated full articles (`1500` chars) blindly, `extract_entity_context()` localizes sentences mentioning target aliases via boundary-safe regex (`window_before=1`, `window_after=1`) with left-extension on Hindi attribution cues (`अधिकारियों ने बताया`, `के अनुसार`) and right-extension on discourse contrast/negation cues (`हालांकि`, `लेकिन`, `खंडन`).
4. **Adaptive Temporal Clustering & Hybrid Dict Guards:** Incremental clustering pairs TF-IDF cosine similarity with adaptive category-aware temporal windows, while dictionary matching applies boundary checks and context disambiguation (`AMBIGUOUS_CONTEXT_CUES`, `CASE_SENSITIVE_ACRONYMS`) to suppress false positives such as common words (*"आप"*, *"सपा"*, *"us"*).
5. **Deterministic Reproducibility:** Seeded RNGs, `DetectorFactory.seed = 0` for `langdetect`, and pinned `build_hf_load_kwargs` inference configs ensure deterministic reruns.

### 6.2 Formalization of Sacred Consensus v1 (`SC-v1`) & Theoretical Critique

Implemented in [`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py), each outlet $o$ initializes at cold-start prior $t_o^{(0)} = 0.50$ (`watchlist`) with governance cutoffs $\tau_{\text{auth}} = 0.65$ (`authenticated`) and $\tau_{\text{block}} = 0.40$ (`blocked`). For each claim $(y_{e,k,o}, c_{e,k,o})$, signed impact maps categories to $[-1, +1]$ via:
$$s(y, c) = \begin{cases} +\text{clip}(c, 0, 1) & y = \text{positive} \\ -\text{clip}(c, 0, 1) & y = \text{negative} \\ 0 & y \in \{\text{neutral}, \text{mixed}\} \end{cases}$$

Using frozen pre-event weights $w_{e,o}^{\text{pre}} = t_o^{\text{pre}} \cdot \mathbb{I}(t_o^{\text{pre}} \ge \tau_{\text{block}})$ (with fallback $1.0$ if all sources are blocked) and syndication discounts $\gamma_{e,k,o}$, effective weight is $w_{e,k,o}^{\text{eff}} = w_{e,o}^{\text{pre}} \cdot \gamma_{e,k,o}$. `SC-v1` computes:
$$S_{e,k} = \frac{\sum_{o \in \mathcal{O}_{e,k}} w_{e,k,o}^{\text{eff}} \cdot s(y_{e,k,o}, c_{e,k,o})}{\sum_{o \in \mathcal{O}_{e,k}} w_{e,k,o}^{\text{eff}}}, \qquad D_{e,k} = \min\!\left(1.0,\; \frac{-\sum_{y \in \mathcal{Y}_3} \tilde{p}_{e,k}(y)\log_2 \tilde{p}_{e,k}(y)}{\log_2 3}\right),$$
where $\tilde{p}_{e,k}$ is the syndication-weighted empirical class distribution over non-blocked outlets. Discrete consensus $\hat{y}_{e,k}$ returns `"mixed"` when $D_{e,k} \ge \tau_{\text{mixed}} (=0.65)$ and at least two distinct non-blocked labels exist, and otherwise $\arg\max_{y \in \mathcal{Y}_3} \sum_{o: y_o=y} w_{e,k,o}^{\text{eff}}$ (ties broken by highest weighted confidence). For corroborated entities ($M_{e,k}^{\text{ind}} \ge 2$), branch deviation $\delta_{e,k,o} = \min(2.0, |s(y_{e,k,o}, c_{e,k,o}) - S_{e,k}|)$ flags outlier branches when $\delta_{e,k,o} \ge \tau_{\text{branch}} (=0.85)$ and feeds a bounded alignment $a_{e,k,o} = \text{clip}(1 - \delta_{e,k,o}, 0, 1)$ into the single event-level EMA trust update ($\alpha = 0.15$):
$$t_o^{\text{post}} = \text{clip}\big((1 - \alpha)t_o^{\text{pre}} + \alpha \bar{a}_{e,o},\; 0,\; 1\big).$$
Entity-level **Situation Criticality Index** combines Severity ($|S_{e,k}|$), Drift Velocity ($|\Delta S|$), Persistence, and Disagreement ($D_{e,k}$) via default weights `(0.35, 0.25, 0.20, 0.20)`.

Our formal audit (`research/sacred_consensus_formalization.md`) uncovered five structural mathematical flaws in `SC-v1`:
1. **Theorem 1 (Label–Score Sign Contradiction):** Vote summation sums $w^{\text{eff}}$ without confidence $c$, whereas $S_{e,k}$ scales by $c$. Thus, 3 equal-trust outlets ($w=0.8$) reporting $(\text{pos}, 0.35)$, $(\text{pos}, 0.35)$, and $(\text{neg}, 0.95)$ give $D = 0.5794 < 0.65 \implies \hat{y} = \text{positive}$, yet $S_{e,k} = -0.0833 < 0$.
2. **Bipolar Contestation Threshold Paradox:** Under exact 50/50 `positive`/`negative` polarization ($0\%$ neutral), binary entropy is $H = 1.0$ bit, giving $D = 1.0 / \log_2 3 \approx 0.6309 < 0.65 = \tau_{\text{mixed}}$. Hence, maximally polarized two-sided events *cannot* reach `"mixed"` in `SC-v1`!
3. **One-Way Trapdoor Quarantine:** Because `ingestion/common.py` marks posts from `blocked` outlets as `"quarantined"`, downstream NLI skips them completely, creating a non-ergodic absorbing barrier ($n_{\text{recover}} = \infty$ in production) even if an outlet rehabilitates.
4. **Slow Corruption Reaction & Cold-Start Sybil Exposure:** An `authenticated` outlet ($t = 0.90$) compromised to emit $a = 0.0$ requires $\lceil \ln(0.40/0.90)/\ln 0.85 \rceil = 5$ corroborated events to cross $\tau_{\text{block}} = 0.40$, while $3$ newly spawned cold-start outlets ($w = 0.50 \times 3 = 1.50$) immediately outvote one $0.90$ anchor.
5. **Proposition 1 (Echo-Chamber Capture):** Cross-event coupled dynamics $S = \mathcal{F}(\mathbf{s}, \mathbf{t}^{(e-1)}), \mathbf{t}^{(e)} = \mathcal{G}(\mathbf{t}^{(e-1)}, \mathbf{s}, \mathbf{S})$ imply that any non-syndicated majority bloc achieving initial voting dominance drives dissenters monotonically below $\tau_{\text{block}}$ in finite steps, locking out truthful minorities permanently.

### 6.3 Candidate Reformulation: Sacred Consensus v2 (`SC-v2`)

To test formal remedies against `SC-v1` and classical baselines, `SC-v2` (implemented in [`research/baselines/truth_discovery.py`](file:///d:/Projects/ERI/OSINT/research/baselines/truth_discovery.py)) introduces five targeted changes while leaving production `consensus/aggregate.py` unmodified prior to validation:
1. **Continuous Belief Aggregation:** Operates over probability vectors $\mathbf{p}_o \in \Delta^{|\mathcal{Y}|-1}$ so $\bar{\mathbf{p}}_{e,k} = \frac{\sum w_{e,k,o}^{\text{eff}} \mathbf{p}_o}{\sum w_{e,k,o}^{\text{eff}}}$ and $S_{e,k} = \bar{p}_+ - \bar{p}_-$ share one distribution, eliminating Theorem 1 contradictions.
2. **Beta-LCB Cold-Start Prior & Super-Linear Weighting:** Reliability follows Beta pseudo-counts $(\alpha_o, \beta_o)$ with cold-start prior $(\alpha_0=2.0, \beta_0=3.0)$ and convex lower confidence bound $w_o^{\text{pre}} = \mathbb{I}(\text{status}_o \ne \text{blocked}) \cdot \max(0, \hat{t}_o - \kappa\sigma_o)^{1.5}$, yielding an initial $\approx 26\times$ weight disadvantage for Sybil newcomers vs. vetted anchors.
3. **Polarity-Aware Mixed Disagreement:** $D_{e,k} = \frac{1}{2}\big[H(\bar{\mathbf{p}}_{e,k}) / \log_2 |\mathcal{Y}| + \text{Var}_w(s)\big]$, triggering `"mixed"` when $D_{e,k} \ge 0.60$ or $\min(\bar{p}_+, \bar{p}_-) \ge 0.35$.
4. **Uncertainty-Gated Continuous-Time Trust & CUSUM Shifts:** Applies exponential shrinkage toward $(\alpha_0, \beta_0)$ with 30-day half-life ($\lambda = 2^{-\Delta\tau/H}$), weights evidence by $(1 - D_{e,k})\gamma_{e,k,o}$ to protect truthful dissenters during genuine contestation, and monitors residual CUSUM $U_o^{(e)} = \max(0, U_o^{(e-1)} + (1 - \bar{a}_{e,o}) - 0.35)$ with alarm at $1.20$ to accelerate forgetting upon sudden betrayal.
5. **Shadow Probation Hysteresis:** Blocked outlets remain evaluated at weight $w = 0.0$ and require recovery above $\tau_{\text{recover}} = 0.48$ (`0.08` deadband) to exit quarantine cleanly.

---

## 7. Experimental Setup

All experiments execute offline on fixed seeds under `Python 3.11.9` and `NumPy 1.26.4` (`Windows-10-10.0.26300-SP0`).

- **Consensus Protocols & Fair Baseline Adaptations:** All five baselines—Majority Voting, Confidence-Weighted Voting, Dawid–Skene (log-space EM with Laplace 0.5 smoothing and $3\times 3$ confusion matrices), TruthFinder (negative-log unreliability weights and implication damping), and CRH (event-normalized loss across missingness)—skip missing outlets without neutral imputation. Dawid–Skene, TruthFinder, and CRH run in full offline batch mode over all events in a stream (accessing future items without warm-up handicaps), whereas Majority Vote, Confidence-Weighted, `SC-v1`, and `SC-v2` operate strictly online chronologically. Regimes 1–5 evaluate exclusively on 3 single-truth classes (`positive`, `negative`, `neutral`) so 3-class baselines face no label-space disadvantage; Regime 6 and the 24 real curated events evaluate full 4-class `mixed` support.
- **Ablation & Hyperparameter Split Hygiene:** Validation tuning uses seeds `[11, 22, 33]` (`ablation_sensitivity_results.json`), while held-out ablations use disjoint seeds `[42, 101, 202]`; cross-experiment statistical audits scale ablations and multi-regime comparisons to $K = 10$ independent seeds (`[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`).
- **Statistical Methodology (`research/experiments/statistical_audit.py`):** To prevent pseudo-replication, claims nested within the same event or article are **never** treated as independent observations:
  - Multi-seed streams treat each seeded run ($K=10$) as one paired experimental unit (Wilcoxon signed-rank test, paired Cohen's $d$, percentile bootstrap CI).
  - Event clustering (`15` test events), entity extraction (`28` articles), impact classification (`22` article clusters over `28` test items), and error propagation (`12` gold events) use **clustered block bootstrap** ($B = 2000$) resampling whole events/articles with replacement, paired with exact two-sided McNemar tests (Cohen's $g$) and **Holm–Bonferroni step-down correction** ($\alpha = 0.05$) within each family (Holm, 1979; McNemar, 1947).
- **Explicitly Pending / Skipped Experiments (Environment & Data Constraints):** Seven neural/LLM evaluations are **pending** and marked unfilled rather than simulated or approximated:
  - Clustering dense encoders: `l3cube-pune/hindi-sentence-bert-nli`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`ImportError: huggingface-hub>=0.19.3,<1.0 required, found huggingface-hub==1.33.0`).
  - NER transformers: `ai4bharat/IndicNER`, `mirfan899/hindi-roberta-ner` (same `huggingface-hub==1.33.0` lock; only deterministic regex dictionary systems and a separate gold-span resolution diagnostic ran live).
  - Impact neural/LLM suite: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (`huggingface-hub==1.33.0` lock), few-shot LLM (offline sandbox, no API endpoint), and fine-tuned `xlm-roberta-base` (`28` train examples $< 100$-sample threshold; TF-IDF Logistic Regression ran instead).

---

## 8. Baseline Comparisons

### 8.1 Upstream Subtask Benchmarks (Real Hindi & Controlled Benchmarks)

1. **Deduplication & Syndication (`dedup_benchmark.json`, $N = 26$ pairs):** A widely assumed cosine threshold of `0.92` fails completely on paraphrases and syndicated wire modifications (`Recall = 0.2667`, `F1 = 0.4211` across MinHash, SimHash, TF-IDF cosine, and Hybrid). On clean Hindi text, `tfidf_cosine` (`char_wb` 3–5) and `hybrid` achieve `F1 = 1.0000` at threshold `0.25–0.35`, while body-length-guarded `hybrid_body_guard` (`0.5*MinHash + 0.5*TF-IDF`) lowers false similarity on shared-headline divergent-body hard negatives by `42%` (`0.1578 -> 0.0916`), delivering `Precision = 1.0000`, `Recall = 0.8667`, `F1 = 0.9286` at calibrated operating threshold `0.30` (`F1 = 0.9655` at `0.25`).
2. **Event Clustering (`event_clustering_gold.jsonl`, Test = `46` articles, `15` events):** Dev-tuned `tfidf__incremental_adaptive` and `tfidf__incremental_unbounded` achieve `ARI = 0.8635`, `NMI = 0.9427`, `B3-F1 = 0.9130`, `Purity = 0.9348` (`8` false merges, `15` false splits), vastly exceeding the prototype's legacy `0.78` threshold (`ARI = 0.0000`, `B3-F1 = 0.4918`, `46` predicted singletons) and outperforming `tfidf__agglomerative_adaptive` (`B3-F1 = 0.8622`) and `tfidf__umap_hdbscan` (`B3-F1 = 0.6792`, `145` false merges). Crucially, under **15-event block bootstrap**, `incremental_adaptive` gains over `umap_hdbscan` (`ΔB3-F1 = +0.1488`, 95% CI `[-0.0324, 0.2236]`, Holm $p = 0.3040$) and `agglomerative` (`ΔB3-F1 = +0.0131`, CI `[0.0, 0.0444]`, Holm $p = 0.7520$) are **not statistically significant**, and identical clustering scores across `unbounded`, `72h`, `168h`, and `adaptive` temporal modes reflect the tight 2-month collection span (`0/3` recurring false merges even unbounded).
3. **Entity Extraction (`entity_benchmark_gold.jsonl`, $N = 28$ articles, `141` mentions):** Live ambiguity-guarded dictionary extraction (`dict_only`) improves `Micro-F1` slightly over `dict_unguarded` (`0.6000` vs. `0.5938`, eliminating `2` ambiguous word traps such as *Gold*/*Power*), with `Resolution Acc = 0.9048` and `ambiguous_alias Recall = 1.0000`, yet suffers `PER F1 = 0.0000` and `OOV Coverage = 0.0000` (`58` OOV misses). With only `1` discordant article (`b=1, c=0`), improvement over `dict_unguarded` is statistically insignificant (exact McNemar $p = 1.0000$, article-boot $\Delta\text{F1} = +0.0062$, CI `[0.0, 0.016]`). A non-live diagnostic fusing gold `PER/ORG/LOC` spans with dictionary matching reaches `Micro-F1 = 0.9040` and `Macro-F1 = 0.9009`, illustrating the ceiling expected once transformer NER runs.
4. **Impact Classification (`impact_4class_gold.jsonl`, Test = `28` pairs, `22` article clusters):** On dev-tuned models, `lexicon_rule_full_ctx` (`Acc = 0.5714`, `Macro-F1 = 0.5642`, `ECE = 0.3121`) and `lexicon_rule_entity_ctx` (`Acc = 0.5714`, `Macro-F1 = 0.5624`, `ECE = 0.2992`, `Mixed F1 = 0.6087`) outperform small-sample `supervised_tfidf_logreg_full_ctx` (`Acc = 0.4286`, `Macro-F1 = 0.4329`) and `entity_ctx` (`Acc = 0.3571`, `Macro-F1 = 0.3500`), yet lexicon entity-windowing shows **no meaningful Macro-F1 difference vs. full context** (`-0.0018`, article-clustered 95% CI `[-0.0117, 0.0156]`, Holm $p = 1.0000$), and neither gain over TF-IDF Logistic Regression survives clustered testing (`+0.1666`, Holm $p = 0.3740$; $+0.2124$, Holm $p = 0.1680$). Critically, multi-entity articles expose severe lexicon failure (`Acc = 0.1818`).

### 8.2 Consensus vs. Truth Discovery Baselines (Real Curated & 10-Seed Regimes)

Table 1 summarizes performance on the `24` real/curated multi-outlet events alongside 10-seed Holm–Bonferroni statistical comparisons across five synthetic regimes.

| Method | Real 24 Acc | Real 24 Macro-F1 | Real 24 ECE | Real 24 McNemar `b/c` (vs SC-v1) | Real Holm $p$ |
|---|---:|---:|---:|---|---|
| `majority_voting` | 0.8333 | 0.6597 | 0.2153 | `4 / 0` (exact $p=0.1250$) | `0.5000` (no) |
| `confidence_weighted` | 0.8333 | 0.6597 | 0.2655 | `4 / 0` (exact $p=0.1250$) | `0.5000` (no) |
| `dawid_skene` | 0.7083 | 0.4435 | 0.2403 | `7 / 0` (exact $p=0.0156$) | `0.0781` (no) |
| `truthfinder` | 0.8333 | 0.6558 | 0.4641 | `4 / 0` (exact $p=0.1250$) | `0.5000` (no) |
| `crh` | 0.9167 | 0.7083 | **0.1563** | `2 / 0` (exact $p=0.5000$) | `0.5000` (no) |
| `sacred_consensus_v1` | **1.0000** | **1.0000** | 0.3282 | Reference (`b=SC only`) | Reference |
| `sacred_consensus_v2` | 0.9167 | 0.7173 | 0.2848 | — | — |

On real curated events ($N=24$), while `SC-v1` achieves `1.0000` accuracy and never trails any baseline (`c = 0`), **none of the pairwise McNemar tests remain significant at $\alpha=0.05$ after Holm–Bonferroni correction** due to small sample size ($N=24$). Moreover, `CRH` exhibits cleaner signed calibration (`ECE = 0.1563`, `Signed MAE = 0.0991`) than `SC-v1` (`0.3282`, `0.1239`).

Table 2 reports **$K = 10$-seed statistical comparisons** from `statistical_validation_report.md` (with `5`-seed corruption/recovery context from `consensus_benchmark_report.md`):

| Stress Regime (Evaluated SC) | SC Mean±Std | Strongest Baseline (Mean±Std) | $\Delta$ Acc Range vs 5 Baselines | 10-Seed Holm Significance Verdict |
|---|---|---|---|---|
| `syndicated_duplication` (`SC-v1`) | `0.794 ± 0.081` | `majority`/`conf`/`truthfinder` (`0.233–0.236`) | `+0.558` to `+0.567` | **ALL 5 SIG** ($p_{\text{Holm}}=0.0098$, $d \ge +9.92$) |
| `adversarial_sensationalist` (`SC-v1`) | `0.933 ± 0.048` | `truthfinder` (`0.831 ± 0.055`), `dawid_skene` (`0.780 ± 0.261`) | `+0.103` to `+0.778` | **4 of 5 SIG** ($p=0.0098$); vs `dawid_skene` **NS** ($p=0.4102$) |
| `genuine_mixed_disagreement` (`SC-v2`) | `0.981 ± 0.019` | `truthfinder` (`0.603 ± 0.013`) | `+0.378` to `+0.414` | **ALL 5 SIG** ($p_{\text{Holm}}=0.0098$, $d \ge +10.88$) |
| `correlated_faction` (`SC-v1`) | `0.472 ± 0.296` | `majority`/`conf` (`0.428 ± 0.071`), `crh` (`0.250 ± 0.070`) | `+0.044` to `+0.222` | **ALL 5 NS** ($p_{\text{Holm}} \in [0.2344, 1.0000]$) |
| `truthful_minority` (`SC-v1`) | `0.300 ± 0.073` | `majority`/`conf` (`0.458 ± 0.070`), `truthfinder` (`0.403 ± 0.075`) | `-0.158` to `+0.042` | **NEGATIVE RESULT:** Sig worse than Majority/Conf/TF ($p=0.0098$)! |

*(On 5-seed `sudden_corruption_recovery`, `SC-v1` achieved `0.925` overall / `0.947` post-recovery and `SC-v2` `0.940` overall / `0.960` post-recovery vs. `dawid_skene`/`truthfinder` at `0.975 / 0.973`, showing competitive recovery **provided** the ingestion trapdoor is bypassed; under `truthful_minority`, `SC-v1` suffers `0.60` Minority False Quarantine Rate vs. `0.20` under `SC-v2`.)*

---

## 9. Ablation Studies

To isolate genuine algorithmic drivers without test leakage, hyperparameters were explored on validation seeds `[11, 22, 33]` and evaluated both on held-out seeds `[42, 101, 202]` (`ablation_sensitivity_report.md`) and across $10$ independent seeds (`statistical_validation_report.md`):

| Leave-One-Out Variant | 3-Seed Acc (±Std) | 3-Seed Macro-F1 | 10-Seed Complete±Std | 10-Seed Ablated±Std | 10-Seed $\Delta$Acc (Boot CI) | Wilcoxon / Holm $p$ |
|---|---:|---:|---:|---:|---|---|
| `complete` | `0.9697 (±0.0227)` | `0.9728` | `0.973±0.015` | Reference | Reference | Reference |
| `no_adaptive_trust` | `0.6666 (±0.0086)` | `0.7297` | `0.973±0.015` | `0.620±0.044` | **`+0.353`** (`[0.3255, 0.38]`) | **`0.0020` / `0.0156` (YES)** |
| `no_disagreement_entropy` | `0.8970 (±0.0227)` | `0.6997` | `0.973±0.015` | `0.900±0.015` | **`+0.073`** (`[0.0727, 0.0727]`) | **`0.0020` / `0.0156` (YES)** |
| `no_quarantine` | `0.9091 (±0.0393)` | `0.9231` | `0.973±0.015` | `0.938±0.035` | **`+0.035`** (`[0.02, 0.0492]`) | **`0.0078` / `0.0469` (YES)** |
| `no_syndication_det` | `0.9576 (±0.0309)` | `0.9631` | `0.973±0.015` | `0.962±0.023` | `+0.011` (`[0.0036, 0.0182]`) | `0.0625` / `0.3125` (no) |
| `no_recovery` | `0.9697 (±0.0227)` | `0.9728` | `0.973±0.015` | `0.962±0.030` | `+0.011` (`[0.0, 0.0291]`) | `0.5000` / `1.0000` (no) |
| `no_confidence_weight` | `0.9576 (±0.0309)` | `0.9333` | `0.973±0.015` | `0.967±0.022` | `+0.005` (`[0.0, 0.0145]`) | `0.5000` / `1.0000` (no) |
| `no_ema_evolution` | `0.9697 (±0.0086)` | `0.9745` | `0.973±0.015` | `0.971±0.009` | `+0.002` (`[-0.0054, 0.0091]`) | `0.6250` / `1.0000` (no) |
| `no_outlet_dedup` | `0.9697 (±0.0227)` | `0.9728` | `0.973±0.015` | `0.973±0.015` | `+0.000` (`[0.0, 0.0]`) | `1.0000` / `1.0000` (no) |

Three insights follow from this ablation audit:
- **Significant core drivers:** Adaptive reliability weighting, disagreement entropy (which stabilizes `mixed` Macro-F1 from `0.6997` to `0.9728`), and active quarantine gating produce statistically supported improvements.
- **Non-significant or redundant components:** On the unified evaluation stream, removing `ema_evolution` (substituting cumulative mean), `confidence_weight`, `outlet_dedup` (because downstream syndication already discounts intra-outlet repeats), `syndication_det` (due to high-trust anchors overriding wire copies on majority of non-dup steps), or `recovery` (`no_recovery` only degrades `swing_good` final trust `0.8631 -> 0.3723` rather than event accuracy) did not reach statistical significance over 10 seeds. Notably, syndication clustering adds essentially the entirety of computational runtime (`1907 ms` vs. `2.2 ms` per 55-event run).
- **Hyperparameter & SCI Sensitivity:** Lowering `mixed_disagreement_threshold` from `0.65` to `0.45` collapses accuracy (`0.9818 -> 0.6424`), while raising `trust_block_threshold` to `0.60` destabilizes consensus (`0.9818 -> 0.7030 ± 0.1588`). Thresholds `trust_auth_threshold` and `branch_deviation_threshold` tune governance/outlier precision (`Auth F1`, `Outlier F1`) orthogonally to consensus accuracy. On held-out Situation Criticality Index (`SCI`) evaluation, multi-signal `severity_heavy_0.50_0.25_0.15_0.10` achieves `Status Accuracy = 0.8417`, `Macro-F1 = 0.7857` (`ESCALATING F1 = 0.7957`), outperforming `default` (`0.8333`, `0.7592`) and far exceeding single-signal `severity_only` (`0.6972`, `0.6833`). Validation-selected aggressive thresholds slightly overfit (`0.9515 ± 0.0227` test vs. `0.9697` defaults).

---

## 10. Adversarial Evaluation

> *Scope Clarification: All adversarial evaluations use controlled synthetic generators (`3` seeds `[42, 101, 202]`, `36` events/scenario) and validate algorithmic behavior under stylized threats—not empirical robustness on real news.*

Across 13 controlled adversarial scenarios (`adversarial_eval_report.md`):
- **Adversarial & Syndicated Flooding:** Under `adversarial_40pct`, `SC-v1` (`0.843`) and `SC-v2` (`0.852`) resist high-confidence spin that crushes `confidence_weighted` (`0.305`) and degrades `majority_voting` (`0.741`) and `crh` (`0.611`), though offline batch `dawid_skene` reaches `1.000` when adversarial flips stay systematic and stationary. On `syndicated_content`, `SC-v1` (`0.843`) and `SC-v2` (`0.898`) avoid collapse vs. `0.259–0.361` for all non-deduplicating baselines; across `duplication_ratio = 0.6`, `SC-v1`/`SC-v2` retain `0.833–0.843` while every baseline drops to `0.324`.
- **Vulnerability under Non-Copy Correlation, Sparse Reporting & Truthful Minorities:** Without verbatim copy cues, `SC-v1` degrades to `0.694` under paraphrased `coordinated_behavior`, drops to `0.481` under `missing_incomplete_reporting` (vs. `0.917` Dawid–Skene), and collapses to `0.213` on `minority_truthful` dissent (`SC-v2`: `0.417`; vs. `0.509` majority vote) when 8-to-2 uncorrelated majorities override the trusted minority.
- **Corruption & Recovery Trajectory (Seed 42):** Tracking a compromised credible outlet from $t=0\dots 35$, `SC-v1` drops to trust `0.1613` at $t=19$ and recovers to `0.7481` by $t=35$ (`SC-v2`: `0.3731 -> 0.6006`), demonstrating reversible calibration once shadow probation bypasses hard ingestion blocking.

---

## 11. Real-World Case Studies

Using our collected Hindi/code-mixed corpus (`case_studies_report.md`, `24` real articles across `3` events, Dec 7–10), we compare Sacred Consensus (reusing `collapse_outlet_claims` and `compute_syndication_factors`) against unweighted article aggregation while preserving contradictory evidence:

1. **Case Study 2 (`ev_fed_market`): US Fed Rate Hike, Indian IT Equities & Gold Divergence (`7` articles, `4` outlets):** All outlets agree on `IT Sector` (`negative`, `-0.8600`, $D=0.0000$). On `Gold`, multiple opposing reports (`navbharatlive.com` `positive` vs. `aajtak.in` `negative` and `indiatv.in` `neutral`) yield maximum entropy $D = 1.0000$: unweighted aggregation forces label `negative` (`-0.0100`), whereas Sacred Consensus preserves contestation as **`mixed`** (`-0.0100`). Final `SCI = 0.4333` (`STABLE`).
2. **Case Study 1 (`ev_modi_tour`): PM Modi's 4-Nation Diplomatic Tour & Canada Visit (`10` articles, `4` outlets):** Collapsing repeated articles from `aajtak.in` (`4`) and `news18.com` (`3`) to `4` outlet votes increases `India` consensus clarity (`+0.5840 -> +0.6289`, $D: 0.5560 -> 0.5119$) and preserves dissenting security/diplomatic framing from `bbc.com` (`441f7089ec`, `negative` toward *Narendra Modi* on PM Mark Carney's absence) and `news18.com` (`16f6ce19d5`, threat warnings). Importantly, dictionary NER misses person target `Narendra Modi` (resolved only via case-audit preservation). Final `SCI = 0.1431` (`STABLE`).
3. **Case Study 3 (`ev_bhullar`): Ex-Minister Laljit Singh Bhullar Jail Suicide & Judicial Probe (`7` articles, `5` outlets):** Multi-article outlets (`aajtak.in`, `news18.com`) dominate unweighted voting on `Aam Aadmi Party` ($D = 0.4555$), whereas outlet-collapsed Sacred Consensus concentrates agreement (`negative`, `-0.7888`, $D = 0.0000$) while flagging `news18.com`'s neutral report (`dd2b4e4e80`) and procedural inquiry updates (`amarujala.com`, `ndtv.com`) on `Punjab` in contradictory evidence inspection. Final `SCI = 0.4700` (`STABLE`).

**Cross-Case Epistemic & Collection Findings:** Across all three real events, `lexicon_rule_entity_ctx` agrees with human-annotated framing only `0.5833–0.7000` of the time, confirming lexicon limits on real headlines; RSS feeds omitted primary institutional documents (`federalreserve.gov`, `mea.gov.in`, judicial notifications) and truncated Google News snippets (`8a6391e23e`, `fcf6fe90ab`, etc.) and live video descriptions (`4dfbf9a475`), causing `bbc.com` to dip modestly to `0.4528` ($\Delta = -0.0472$) after diverging on diplomatic framing before recovering to `0.5108` after event 3.

---

## 12. Error Analysis

### 12.1 Component-Level Failure Modes

- **Event Clustering Errors (`46`-article test set):** Best TF-IDF incremental clustering suffers `8` false merges between topically distinct legislative/political stories sharing Hindi vocabulary (*बिल*, *सरकार*, *विधानसभा*, *कांग्रेस*, *बीजेपी*—merging `ev_karnataka_anticonv` with `ev_fcra_jpc` and `ev_india_bloc_dec`) and `15` false splits when live television show titles use English pipe formatting (*"Black & White with Anjana Om Kashyap LIVE | ..."*) against pure Devanagari coverage of `ev_modi_tour`.
- **Entity Extraction Errors (`28`-article benchmark):** Dictionary extraction fails on `58` OOV persons/organizations (`Nitin Srivastava`, `Aligarh Muslim University`, `BBC Hindi`) and Devanagari lexical variants (`रूफटॉप सोलर` for *Renewable Energy*, `मल्टी कमोडिटी एक्सचेंज` for *MCX*, `ब्याज दरें` for *Repo Rate*).
- **Impact Classification Errors (`28`-pair test set):** Without pretrained NLI/XLM-R, rule-based polarity struggles on multi-entity trade-off articles (`Acc = 0.1818`), over-predicting `mixed` whenever negative and positive cues coexist anywhere across entities (`Precision = 0.39–0.44` on `mixed`, confusing `6/8` negative gold examples as `mixed`).

### 12.2 End-to-End Error Propagation (`Conditions A–E`)

Evaluating `30` real articles across `12` gold events (`24` `(event, entity)` consensus targets, `error_propagation_report.md`) isolates where end-to-end consensus degrades relative to Oracle Condition A:

| Condition | Clusters | Entities | Impacts | E2E Prec | E2E Rec | E2E F1 | Missing FN / Spurious FP / Wrong Label | Event-Boot $\Delta$Rec vs A (Holm $p$) |
|---|---|---|---|---:|---:|---:|---|---|
| `A_oracle_all` | Oracle | Oracle | Oracle | `1.0000` | `1.0000` | `1.0000` | `0 / 0 / 0` | Reference |
| `A0_oracle_no_dedup` | Oracle | Oracle | Oracle (No Dedup) | `1.0000` | `1.0000` | `1.0000` | `0 / 0 / 0` | `0.0000` |
| `B_pred_clusters` | Predicted | Oracle | Oracle | `0.8077` | `0.8750` | `0.8400` | `0 / 4 / 3` | `+0.1250` (`0.2470`, NS) |
| `C_pred_entities` | Oracle | Predicted | Oracle | `0.2432` | `0.7500` | `0.3673` | `5 / 55 / 1` | **`+0.2500`** (`0.0140`, SIG) |
| `D_pred_impact` | Oracle | Oracle | Predicted | `0.2083` | `0.2083` | `0.2083` | `0 / 0 / 19` | **`+0.7917`** (`0.0000`, SIG) |
| `E_full_predicted` | Predicted | Predicted | Predicted (Deployable) | `0.0735` | `0.2083` | `0.1087` | `5 / 51 / 14` | **`+0.7917`** (`0.0000`, SIG) |

Only Condition `E` reflects deployable offline system performance (`E2E F1 = 0.1087`, Trust MAE `0.0504` vs. Oracle). Representative cascades explain why:
- **Lexicon Framing Failure (`A -> D`, `+0.7917` F1 loss):** In `ev_nipah / Telangana` (`negative`), `ev_vande_bharat / Indian Railways` (`positive`), and `ev_weather_dec / Monsoon and Rainfall` (`negative`), lexicon scoring defaults to `neutral` due to missing domain cues, corrupting final consensus even under perfect clustering and entities.
- **Entity OOV Erasure & Over-Fire (`A -> C`, `+0.6327` F1 loss):** Missing OOV actors (`Revanth Reddy`, `Akhilesh Yadav`, `IRCTC`, `Amit Shah`) drops `5/24` consensus targets (`missing_fn`), while unguarded background mentions generate `55` spurious `(event, entity)` consensus targets.
- **Topic Merger Contamination (`A -> B`, `+0.1600` F1 loss, NS on `N=12` events):** Clustering false merges (`ev_karnataka_anticonv` merged into `ev_bihar_expressway`, `ev_fcra_jpc`, `ev_india_bloc_dec`) distort `ev_akhilesh_rammandir / Samajwadi Party` (`mixed -> positive`) before downstream impact prediction overwrites it to `neutral`.

---

## 13. Limitations and Ethical Considerations

1. **Synthetic vs. Real-World External Validity:** Significant advantages of `SC-v1` and `SC-v2` on syndicated flooding, adversarial spin, and `mixed` contestation were established primarily under controlled synthetic streams (`10` seeds). On real curated events (`N = 24`), `SC-v1` achieved `1.0000` vs. baselines `0.7083–0.9167`, but failed to survive Holm–Bonferroni correction ($p \in [0.0781, 0.5000]$). Real-world superiority remains statistically unestablished at larger sample sizes.
2. **Offline Environment Blockers (Pending Evaluations):** Dependency lock conflicts (`huggingface-hub==1.33.0`) prevented execution of transformer clustering encoders (`hindi-sentence-bert-nli`, `paraphrase-multilingual-MiniLM-L12-v2`), Indic NER transformers (`IndicNER`, `hindi-roberta-ner`), cross-lingual zero-shot NLI (`mDeBERTa-v3-base-mnli-xnli`), and few-shot LLMs; insufficient labeled data (`28` train pairs) prevented `xlm-roberta-base` fine-tuning.
3. **Single-Curator Annotation & Corpus Scope:** No dual-annotator IAA ($\kappa$) was measured (marked pending), and `entity_benchmark_gold.jsonl` ($N=28$), `impact_4class_gold.jsonl` ($N=68$), and `end_to_end_gold.jsonl` ($N=30$) are small diagnostic benchmarks rather than population-scale news corpora.
4. **Truthful Minority Suppression & Censorship Risk:** Our `truthful_minority` experiments prove quantitatively that any consensus-bootstrapped trust mechanism can reinforce majority errors and silence legitimate minority reporting (`SC-v1` FQR `0.60`, accuracy `0.300 ± 0.073`). Deploying automated `blocked` statuses in OSINT tools without human editorial oversight, `SC-v2` shadow probation recovery, and explicit contradiction preservation creates algorithmic echo-chamber and deplatforming risks.
5. **Dual-Use, Epistemic Misinterpretation, and Copyright Governance:** Automated reliability scores reflect *historical consensus alignment*, not journalistic integrity, factual truthfulness, or state-propaganda detection. Presenting entity framing (`positive`/`negative`) as verified fact or equating high disagreement entropy with "misinformation" risks misinforming analysts. Collection strictly respected publisher RSS/terms and stored references without bypassing paywalls.

---

## 14. Conclusion

We audited and transformed the `hindi-osint-pipeline` prototype into an auditable, reproducible OSINT consensus research testbed, releasing both mathematical theory and strict statistical evaluation of `Sacred Consensus`. Across controlled multi-seed evaluations, combining text-semantic syndication discounting, adaptive source reliability, disagreement entropy, and quarantine significantly protects consensus from wire duplication (`+0.558` to `+0.567` accuracy, Holm $p = 0.0098$) and high-confidence spin (`+0.103` to `+0.778`, $p = 0.0098$), while our candidate `SC-v2` belief formulation eliminates Theorem 1 label–score contradictions and resolves bipolar `mixed` contestation (`0.981 ± 0.019`, `+0.378` to `+0.414`, $p = 0.0098$). Equally important, our statistical validation and error-propagation audit establish clear scientific boundaries: `SC-v1` underperforms unweighted voting when truthful outlets are outnumbered by uncorrelated majorities (`-0.158`, $p = 0.0098$), current `N=24` real-world gains are statistically underpowered after multiple-testing correction, and deployable end-to-end performance (`F1 = 0.1087`) is dominated by upstream lexicon impact errors (`+0.7917` cascade loss) and OOV entity misses (`+0.6327` loss). Addressing upstream Indic neural inference in clean dependency environments, scaling multi-annotator real corpora with verified IAA, and incorporating correlation-aware source graph estimation represent the critical path toward deployable reliability.

---

## 15. References

- **Bagga, A., & Baldwin, B. (1998).** Algorithms for scoring coreference chains. *Proceedings of the First International Conference on Language Resources and Evaluation (LREC) Workshop on Linguistics Coreference*, 563–566.
- **Broder, A. Z. (1997).** On the resemblance and containment of documents. *Proceedings of Compression and Complexity of SEQUENCES 1997*, IEEE, 21–29.
- **Charikar, M. S. (2002).** Similarity estimation techniques from rounding algorithms. *Proceedings of the 34th Annual ACM Symposium on Theory of Computing (STOC '02)*, 380–388.
- **Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020).** Unsupervised cross-lingual representation learning at scale. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL '20)*, 8440–8451.
- **Dawid, A. P., & Skene, A. M. (1979).** Maximum likelihood estimation of observer error-rates using the EM algorithm. *Journal of the Royal Statistical Society: Series C (Applied Statistics)*, 28(1), 20–28.
- **Dong, X. L., Berti-Equille, L., & Srivastava, D. (2009).** Integrating conflicting data: The role of source dependence. *Proceedings of the VLDB Endowment (PVLDB)*, 2(1), 550–561.
- **Dong, X. L., Berti-Equille, L., & Srivastava, D. (2009).** Truth discovery and copying detection in a dynamic world. *Proceedings of the VLDB Endowment (PVLDB)*, 2(1), 562–573.
- **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning (ICML '17)*, PMLR, 1321–1330.
- **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- **Hubert, L., & Arabie, P. (1985).** Comparing partitions. *Journal of Classification*, 2(1), 193–218.
- **Laurer, M., van Atteveldt, W., Casas, A., & Welbers, K. (2024).** Less annotating, more classifying: Addressing the data scarcity issue of supervised machine learning with deep transfer learning and BERT-NLI. *Political Analysis*, 32(1), 84–100.
- **Li, Q., Li, Y., Gao, J., Su, L., Zhao, B., Demirbas, M., Fan, W., & Han, J. (2015).** A confidence-aware approach for truth discovery on long-tail data. *Proceedings of the VLDB Endowment (PVLDB)*, 8(4), 425–436.
- **Li, Q., Li, Y., Gao, J., Zhao, B., Fan, W., & Han, J. (2014).** Resolving conflicts in heterogeneous data by truth discovery and source reliability estimation. *Proceedings of the 2014 ACM SIGMOD International Conference on Management of Data (SIGMOD '14)*, 1187–1198.
- **McInnes, L., Healy, J., & Melville, J. (2018).** UMAP: Uniform Manifold Approximation and Projection for dimension reduction. *arXiv preprint arXiv:1802.03426* / *Journal of Open Source Software*.
- **McNemar, Q. (1947).** Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- **Mhaske, A., Kedia, H., Doddapaneni, S., Khapra, M. M., Kumar, P., Murthy, R., & Kunchukuttan, A. (2023).** Naamapadam: A large-scale named entity annotated data for Indic languages. *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (ACL '23)*.
- **Page, E. S. (1954).** Continuous inspection schemes. *Biometrika*, 41(1/2), 100–115.
- **Reimers, N., & Gurevych, I. (2020).** Making monolingual sentence embeddings multilingual using knowledge distillation. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP '20)*, 4512–4525.
- **Strehl, A., & Ghosh, J. (2002).** Cluster ensembles — A knowledge reuse framework for combining multiple partitions. *Journal of Machine Learning Research (JMLR)*, 3, 583–617.
- **Yin, W., Hay, J., & Roth, D. (2019).** Benchmarking zero-shot text classification: Datasets, evaluation and entailment approach. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP-IJCNLP '19)*, 3914–3923.
- **Yin, X., Han, J., & Yu, P. S. (2007/2008).** Truth discovery with multiple conflicting information providers on the web. *Proceedings of the 13th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '07)* / *IEEE Transactions on Knowledge and Data Engineering (TKDE)*, 20(6), 796–808.
