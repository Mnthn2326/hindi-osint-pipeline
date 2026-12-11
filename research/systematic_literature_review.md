# Systematic Literature Review: Adaptive Trust-Weighted Multi-Source Consensus for Entity-Level Narrative Analysis in Hindi News Media

**Scope:** Systematic review across ten core research areas underpinning *"Adaptive Trust-Weighted Multi-Source Consensus for Entity-Level Narrative Analysis in Hindi News Media"* (`Sacred Consensus`), synthesizing foundational algorithms, multilingual NLP methods, framing/disagreement frameworks, adversarial studies, genuine structural research gaps, and testable empirical hypotheses.  
**Verification Standard:** Every cited publication, DOI, ACL Anthology identifier, dataset, metric, and empirical finding below was verified from academic indices (ACL Anthology, ACM Digital Library, IEEE Xplore, Springer, Royal Statistical Society, Cambridge Core, JAIR, PMLR) without unverified citations.

---

## 1. Taxonomy & Search Strategy Across Ten Research Areas

1. **Multi-source truth discovery:** Iterative and optimization-based aggregation over conflicting sources (`CRH`, `Truth Existence`, `SLR`/`Survey`, `Experimental Benchmarks`).
2. **Source reliability estimation:** Continuous credibility modeling, long-tail sample-size shrinkage (`CATD`, `Latent Credibility Analysis`), and non-stationary dynamic trust (`Evolving Truth`).
3. **Dawid–Skene and TruthFinder:** Foundational EM confusion-matrix aggregation (`Dawid & Skene, 1979`) and Bayesian truth/trust fixed-point iteration (`Yin et al., 2007/2008`).
4. **Correlated information sources:** Dependency/copying detection (`AccuCopy`, `Dynamic Copying`) and lexical similarity sketching (`MinHash`, `SimHash`).
5. **Entity-dependent sentiment analysis:** Political news target-dependent sentiment (`NewsMTSC`) and Hindi Aspect-Based Sentiment Analysis (`ABSA` datasets & hybrid models).
6. **Cross-lingual NLI:** Cross-lingual entailment benchmarks (`XNLI`), multilingual encoders (`XLM-RoBERTa`), and zero/few-shot NLI transfer (`Yin et al., 2019`; `Laurer et al., 2024`).
7. **Hindi and Indic NLP:** Pretrained Indic models & suites (`IndicNLPSuite`/`IndicBERT`, `MuRIL`), Indic NER (`Naamapadam`/`IndicNER`), and Hinglish code-mixed sentiment (`SemEval-2020 Task 9`).
8. **Media framing and narrative analysis:** Policy framing corpora (`Media Frames Corpus`), social-media political framing, and automated media bias taxonomies.
9. **Temporal disagreement detection:** Learning from annotation disagreement & human label variation (`Uma et al., 2021`; `Plank, 2022`), label-distribution benchmarks (`ChaosNLI`), statistical temporal change detection (`Kulkarni et al., 2015`), and CUSUM shift detection (`Page, 1954`).
10. **Adversarial robustness in information aggregation:** Reputation-laundering data poisoning (`Miao et al., 2018`) and comparative poisoning attacks on truth inference (`Tahmasebian et al., 2020`).

---

## 2. Detailed Paper Profiles by Research Area

Each entry strictly records: **Title, Authors, Publication Year, Venue, Research Problem, Proposed Methodology, Dataset, Evaluation Metrics, Main Findings, Limitations, Relevance to Our Work**, and **Verifiable Reference / DOI**.

---

### Area 1: Multi-Source Truth Discovery

#### 1.1 *A Survey on Truth Discovery*
- **Authors:** Yaliang Li, Jing Gao, Chuishi Meng, Qi Li, Lu Su, Bo Zhao, Wei Fan, and Jiawei Han
- **Year / Venue:** 2016, *ACM SIGKDD Explorations Newsletter*, 17(2), 1–16
- **Research Problem:** Systematizing algorithmic design principles, assumptions, and open challenges for resolving conflicts among noisy multi-source providers when ground truth and source reliability are unobserved.
- **Proposed Methodology:** Unified formal categorization of iterative, optimization, and probabilistic graphical truth discovery frameworks across source assumptions (copying, uncertainty, heterogeneity, streaming).
- **Dataset:** Cross-study synthesis spanning web, crowd, sensor, and social media benchmarks.
- **Evaluation Metrics:** Conceptual taxonomy across Accuracy, Error Rate, Precision/Recall, MAE/RMSE, and computational scalability.
- **Main Findings:** Establishes the common fixed-point structure coupling source weights and inferred truth, noting that unsupervised weighting beats voting when errors correlate weakly across sources, but breaks under correlated copying and unmodeled dynamics.
- **Limitations:** Surveys pre-neural truth discovery where source reports are structured tuples rather than noisy extractions from multilingual prose.
- **Relevance:** Provides the canonical baseline taxonomy and identifies why structured-data TD assumptions break on noisy Hindi OSINT NLP outputs.
- **DOI:** [https://doi.org/10.1145/2897350.2897352](https://doi.org/10.1145/2897350.2897352)

#### 1.2 *Resolving Conflicts in Heterogeneous Data by Truth Discovery and Source Reliability Estimation* (**CRH**)
- **Authors:** Qi Li, Yaliang Li, Jing Gao, Bo Zhao, Wei Fan, and Jiawei Han
- **Year / Venue:** 2014, *ACM SIGMOD*, 1187–1198
- **Research Problem:** Estimating source reliability jointly across objects combining heterogeneous data types (continuous scalar metrics + discrete categorical attributes).
- **Proposed Methodology:** Minimizes weighted distance loss jointly over truth estimates and source weights ($\sum_k w_k \sum_i d(v_i^{(k)}, v_i^*)$) constrained by $\sum_k \exp(-w_k) = 1$, solved via alternating coordinate descent (CRH).
- **Dataset:** Real-world multi-source Weather, Stock, and Flight datasets plus synthetic heterogeneous conflict simulations.
- **Evaluation Metrics:** Error Rate (categorical), Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Mean Normalized Weighted Distance (MNWD).
- **Main Findings:** Joint heterogeneous loss shares source reliability evidence across categorical and continuous observations, outperforming isolated single-type TD methods.
- **Limitations:** Assumes single true value per object/property, runs in offline batch mode, and does not down-weight pairwise copying or preserve legitimate `mixed` polarization.
- **Relevance:** Direct mathematical baseline for aggregating dual categorical labels + signed continuous impact scores in `Sacred Consensus`; evaluated directly in our consensus benchmarks (`MAE = 0.0991`, `ECE = 0.1563` on 24 real curated events).
- **DOI:** [https://doi.org/10.1145/2588555.2610509](https://doi.org/10.1145/2588555.2610509)

#### 1.3 *Modeling Truth Existence in Truth Discovery*
- **Authors:** Shi Zhi, Bo Zhao, Wenzhu Tong, Jing Gao, Dian Yu, Heng Ji, and Jiawei Han
- **Year / Venue:** 2015, *ACM SIGKDD*, 1543–1552
- **Research Problem:** Standard TD forces a single candidate answer even on unanswerable ("no-truth") queries where no provider states the truth, corrupting source weights.
- **Proposed Methodology:** Probabilistic graphical model decomposing source behavior into silent rate, true-spoken rate, and false-spoken rate, initialized with an unsupervised Truth Existence Score capturing consistency and source participation.
- **Dataset:** Three real-world multi-source datasets (web knowledge base extraction / entity-attribute benchmarks containing missing/no-truth items).
- **Evaluation Metrics:** Precision, Accuracy (separately on "has-truth" and "no-truth" items), Source Quality Estimation Error.
- **Main Findings:** Explicitly abstaining/filtering no-truth queries improves source reliability calibration and significantly outperforms TruthFinder, Investment, and 3-Estimates.
- **Limitations:** Models binary existence (*truth exists* vs. *missing*), rather than **genuine two-sided contestation (`mixed`)** where multiple mutually incompatible views simultaneously reflect valid perspectives.
- **Relevance:** Directly contrasts with `Sacred Consensus`'s `mixed` / `unverified` consensus states and inspires abstention when all outlets are quarantined.
- **DOI:** [https://doi.org/10.1145/2783258.2783339](https://doi.org/10.1145/2783258.2783339)

#### 1.4 *Truth Discovery Algorithms: An Experimental Evaluation*
- **Authors:** Dalia Attia Waguih and Laure Berti-Équille
- **Year / Venue:** 2014, *QCRI Technical Report / arXiv:1409.6428* (cited alongside PVLDB benchmark suites)
- **Research Problem:** Reproducible comparative evaluation of existing truth discovery algorithms across controlled structural regimes (source coverage, overlap, value formatting, copy rate).
- **Proposed Methodology:** Controlled synthetic and real benchmark harness comparing Cosine, 2-Estimates, 3-Estimates, TruthFinder, Accu, Depen, and CRH-family variants.
- **Dataset:** Real-world Flight/Book/Stock web datasets + parameterized synthetic data generators.
- **Evaluation Metrics:** Precision, Recall, Accuracy, Execution Time.
- **Main Findings:** No single TD algorithm dominates all regimes; copying-aware models win under high redundancy, whereas simple majority/iterative models suffer under correlated low-accuracy sources and missingness.
- **Limitations:** Evaluates structured databases (entity-attribute triples) rather than noisy NLP inference.
- **Relevance:** Validates our experimental design principle of testing baselines fairly across decoupled regimes (duplication, missingness, correlation, adversarial spin).
- **DOI / Link:** [https://doi.org/10.48550/arXiv.1409.6428](https://doi.org/10.48550/arXiv.1409.6428)

---

### Area 2: Source Reliability Estimation

#### 2.1 *A Confidence-Aware Approach for Truth Discovery on Long-Tail Data* (**CATD**)
- **Authors:** Qi Li, Yaliang Li, Jing Gao, Lu Su, Bo Zhao, Murat Demirbas, Wei Fan, and Jiawei Han
- **Year / Venue:** 2015, *PVLDB*, 8(4), 425–436
- **Research Problem:** Long-tail sources with only 1–3 observations receive wildly inflated or deflated point reliability estimates in standard TD.
- **Proposed Methodology:** Weights each source using the upper/lower bound of a $\chi^2$ confidence interval parameterized by its claim sample size $N_k$, shrinking weights of low-count cold-start sources toward conservative uncertainty bounds.
- **Dataset:** Real-world Stock, Weather, and Movie datasets exhibiting heavy-tailed source participation + long-tail synthetic streams.
- **Evaluation Metrics:** Error Rate, MAE, RMSE.
- **Main Findings:** Confidence-interval shrinkage prevents sparse noisy/lucky sources from overpowering established providers, substantially cutting MAE/RMSE vs. TruthFinder and CRH on skewed participation.
- **Limitations:** Batch offline objective; assumes stationarity over the dataset horizon.
- **Relevance:** Exposed why `SC-v1` (`DEFAULT_TRUST = 0.50` regardless of `total_claims = 0`) is vulnerable to cold-start Sybil flooding and motivated our Beta Lower Confidence Bound (LCB) shrinkage in `SC-v2`.
- **Link / Archive:** [https://www.vldb.org/pvldb/vol8/p425-li.pdf](https://www.vldb.org/pvldb/vol8/p425-li.pdf)

#### 2.2 *Latent Credibility Analysis* (**LCA**)
- **Authors:** Jeff Pasternack and Dan Roth
- **Year / Venue:** 2013, *ACM WWW*, 1009–1020
- **Research Problem:** Heuristic truth-finders lack principled probabilistic generative semantics explaining *why* sources agree or copy and how honest mistakes vs. guessing operate.
- **Proposed Methodology:** Four probabilistic graphical models (`Guess`, `Mistake`, `Lie`, `SimpleLCA`) learned via EM, modeling explicit latent source confusion matrices, honesty probabilities, and prior belief assertions.
- **Dataset:** Wikipedia infoboxes, Biography birthdates/deaths, Flight/Book/Stock web datasets, Population facts.
- **Evaluation Metrics:** Accuracy (fraction of facts resolved correctly), Error Rate relative to Majority Vote and TruthFinder.
- **Main Findings:** Principled generative priors and explicit `Lie`/`Guess` latent parameters outperform heuristic TruthFinder and Sums/Investment on dense fact-checking.
- **Limitations:** Assumes discrete factual ground truth with clean source claims and static batch EM inference.
- **Relevance:** Formalizes distinction between random error, prior bias, and intentional adversarial inversion—a distinction `SC-v1` misses (`alignment = 0` saturates identically on moderate vs. inverted spin).
- **DOI:** [https://doi.org/10.1145/2488388.2488476](https://doi.org/10.1145/2488388.2488476)

#### 2.3 *On the Discovery of Evolving Truth* (**DynaTD**)
- **Authors:** Yaliang Li, Qi Li, Jing Gao, Lu Su, Bo Zhao, Wei Fan, and Jiawei Han
- **Year / Venue:** 2015, *ACM SIGKDD*, 675–684
- **Research Problem:** Tracking objects whose true states evolve over time alongside sources whose reliability drifts non-stationarily in streaming environments.
- **Proposed Methodology:** Incremental optimization modeling temporal smoothness across consecutive timestamps and exponential decay forgetting of historical source errors ($\lambda^{\Delta t}$).
- **Dataset:** 88-city US Weather forecasts, longitudinal Stock records, and Flight status streams.
- **Evaluation Metrics:** MAE, RMSE, Running Time (streaming throughput).
- **Main Findings:** Incorporating temporal continuity and incremental forgetting yields lower MAE/RMSE than static TruthFinder, CRH, and CATD while running online.
- **Limitations:** Designed for continuous/ordinal smoothly varying signals (temperatures, prices); sharp discontinuous shifts in discrete news narratives do not satisfy smooth random-walk priors.
- **Relevance:** Directly highlighted `SC-v1`'s bug where event-index EMA ($\alpha = 0.15$) ignores inter-event timestamps $\Delta\tau$ and inspired `SC-v2`'s continuous-time decay $2^{-\Delta\tau / H}$.
- **DOI:** [https://doi.org/10.1145/2783258.2783277](https://doi.org/10.1145/2783258.2783277)

---

### Area 3: Dawid–Skene and TruthFinder

#### 3.1 *Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm* (**Dawid–Skene**)
- **Authors:** A. Philip Dawid and Allan M. Skene
- **Year / Venue:** 1979, *Journal of the Royal Statistical Society: Series C (Applied Statistics)*, 28(1), 20–28
- **Research Problem:** Estimating categorical patient states and observer sensitivity/specificity when multiple clinicians disagree and no gold label exists.
- **Proposed Methodology:** Expectation-Maximization (EM) over a latent class model assigning each source $o$ a full $|\mathcal{Y}| \times |\mathcal{Y}|$ confusion matrix $\pi^{(o)}_{j,\ell} = P(\hat{y}_o = \ell \mid y^* = j)$.
- **Dataset:** Medical anesthetic pre-operative clinical assessments (45 patients, 5 anesthetists).
- **Evaluation Metrics:** Maximum-likelihood parameter convergence and posterior class probabilities.
- **Main Findings:** Crucially learns *confusion directionality*—meaning a consistently wrong/inverted source ($\pi_{\text{pos},\text{neg}} \approx 1$) remains informative via probabilistic inversion rather than dead-weight exclusion.
- **Limitations:** Assumes conditional independence across raters given $y^*$, batch stationary parameters, and struggles on cold-start raters or non-existent `mixed` classes unless explicitly modeled (leading to `0.7083` Acc on our 24 curated 4-class events).
- **Relevance:** Benchmark gold-standard EM baseline in our evaluation; explains why Dawid–Skene excels (`1.000` Acc) on stationary synthetic adversarial flips yet drops when faced with unseen `mixed` events or copying blocs (`0.260`).
- **DOI:** [https://doi.org/10.2307/2346806](https://doi.org/10.2307/2346806)

#### 3.2 *Truth Discovery with Multiple Conflicting Information Providers on the Web* (**TruthFinder**)
- **Authors:** Xiaoxin Yin, Jiawei Han, and Philip S. Yu
- **Year / Venue:** 2007 (*ACM SIGKDD*, 1045–1049) / 2008 (*IEEE TKDE*, 20(6), 796–808)
- **Research Problem:** Resolving contradictory attribute values across millions of unvetted web pages without manual supervision ("The Veracity Problem").
- **Proposed Methodology:** Iterative fixed-point propagation translating source trustworthiness $t(w)$ into log-odds weights $-\ln(1 - t(w))$, incorporating pairwise attribute *implication* similarity $imp(f_1 \to f_2)$ and heuristic damping ($\rho = 0.5$) against redundant copying.
- **Dataset:** AbeBooks book author dataset (1,263 books, 877 bookstores), City Runtime movies/facts.
- **Evaluation Metrics:** Precision / Accuracy of resolved facts vs. majority voting (`VOTE`), iteration runtime.
- **Main Findings:** Log-odds weighting combined with value implication significantly beats unweighted voting (`TruthFinder` reached high accuracy on Bookstore benchmarks where majority failed on incomplete/copied listings).
- **Limitations:** Heuristic implication factors operate only on attribute value similarity (not news prose syntax), lack explicit online betrayal detection, and assume a single factual ground truth.
- **Relevance:** Serves as one of our five primary comparative baselines and motivates why log-odds / super-linear trust advantages beat linear weights ($w = t$).
- **DOI:** KDD '07 [https://doi.org/10.1145/1281192.1281309](https://doi.org/10.1145/1281192.1281309) / TKDE '08 [https://doi.org/10.1109/TKDE.2007.190745](https://doi.org/10.1109/TKDE.2007.190745)

---

### Area 4: Correlated Information Sources

#### 4.1 *Integrating Conflicting Data: The Role of Source Dependence* (**AccuCopy**)
- **Authors:** Xin Luna Dong, Laure Berti-Équille, and Divesh Srivastava
- **Year / Venue:** 2009, *PVLDB*, 2(1), 550–561
- **Research Problem:** Separating independent corroboration from multi-source copying (where copied false values rapidly outvote isolated true providers).
- **Proposed Methodology:** Bayesian model inferring directed pairwise copying probabilities between sources from shared *false*-value co-occurrence likelihoods across items, discounting copied vote weights in `Accu` / `AccuCopy` / `AccuSim`.
- **Dataset:** Real Deep Web **Flight** status dataset (copying among low-accuracy sites) and **Stock** dataset (copying among high-accuracy sources) + synthetic graphs.
- **Evaluation Metrics:** Precision, Recall, Accuracy of true value discovery.
- **Main Findings:** Discounting inferred copy edges pushes Flight precision up to `0.943–0.987` and Stock precision up to `0.941–0.958`, resolving low-accuracy copying collapses that defeat naive `VOTE` and `TruthFinder`.
- **Limitations:** Requires observing *many historical shared claims* to infer statistical dependency edges; blind to copying on **cold-start events** or fresh news wires where prose evidence already exists inside the text itself.
- **Relevance:** Directly explains our complementary text-level syndication discounting (`hybrid_body_guard` $\to 1/m$ per cluster) while highlighting why **non-copy correlated paraphrasing** (`coordinated_behavior`) remains unsolved when text differs lexically.
- **DOI:** [https://doi.org/10.14778/1687627.1687689](https://doi.org/10.14778/1687627.1687689)

#### 4.2 *Truth Discovery and Copying Detection in a Dynamic World*
- **Authors:** Xin Luna Dong, Laure Berti-Équille, and Divesh Srivastava
- **Year / Venue:** 2009, *PVLDB*, 2(1), 562–573
- **Research Problem:** Detecting when sources dynamically begin or stop copying one another over chronological update histories (`coverage`, `exactness`, `freshness`).
- **Proposed Methodology:** Hidden Markov Model (HMM) tracking latent copying state transitions between source pairs over update timestamps.
- **Dataset:** Longitudinal Web Flight and Weather/Stock update streams.
- **Evaluation Metrics:** Precision/Recall of copy-pair detection, update freshness, value accuracy.
- **Main Findings:** Temporal precedence of publication timestamps plus HMM transitions robustly recovers dynamic copier-original relationships.
- **Limitations:** Assumes slow, traceable database field edits rather than simultaneous news syndication bursts published within minutes of wire alerts.
- **Relevance:** Motivates incorporating temporal precedence alongside text clustering in news syndication auditing.
- **DOI:** [https://doi.org/10.14778/1687627.1687690](https://doi.org/10.14778/1687627.1687690)

#### 4.3 *On the Resemblance and Containment of Documents* (**MinHash**) & *Similarity Estimation Techniques from Rounding Algorithms* (**SimHash**)
- **Authors:** Andrei Z. Broder (1997); Moses S. Charikar (2002)
- **Year / Venue:** 1997, *IEEE SEQUENCES*, 21–29; 2002, *ACM STOC*, 380–388
- **Research Problem:** Sub-linear estimation of set Jaccard resemblance/containment (`Broder, 1997`) and cosine vector angle similarity (`Charikar, 2002`) across large text corpora.
- **Proposed Methodology:** Min-wise independent permutations over $w$-shingles (`MinHash`) and random hyperplane rounding signatures (`SimHash`).
- **Dataset:** AltaVista web crawl documents (Broder); theoretical/metric benchmarks (Charikar).
- **Evaluation Metrics:** Signature sketch approximation variance, pairwise Precision/Recall/F1 on near-duplicates.
- **Main Findings:** Compact fixed-width sketches approximate lexical resemblance and cosine similarity reliably in linear time per document pair.
- **Limitations:** Pure surface shingling struggles under cross-headline body modifications or heavy abstractive paraphrasing unless combined with body-text guards and domain calibration.
- **Relevance:** Forms the algorithmic foundation evaluated empirically in `research/dedup_and_syndication.md` (`SimHash F1 = 0.8889`, `MinHash 0.8966`, `hybrid_body_guard F1 = 0.9655` vs. naive `0.92` threshold failure `F1 = 0.4211`).
- **Links:** [ACM STOC '02 Charikar](https://dl.acm.org/doi/10.1145/509907.509965) / [IEEE SEQUENCES '97 Broder](https://ieeexplore.ieee.org/document/666900)

---

### Area 5: Entity-Dependent Sentiment Analysis

#### 5.1 *NewsMTSC: A Dataset for (Multi-)Target-dependent Sentiment Classification in Political News Articles*
- **Authors:** Felix Hamborg and Karsten Donnay
- **Year / Venue:** 2021, *EACL*, 1663–1675
- **Research Problem:** Standard document sentiment fails on news articles mentioning multiple political actors with opposite framing in the same sentence or paragraph.
- **Proposed Methodology:** Expert-curated political news target-sentiment corpus + `GRU-TSC` combining RoBERTa contextual representations, target masking, and sentiment lexicons via BiGRU aggregation.
- **Dataset:** `NewsMTSC` (`> 11,000` sentences annotated by $\ge 5$ raters, split into real-world `rw` and multi-target `mt` test suites).
- **Evaluation Metrics:** Macro-averaged F1 ($F1_m$), Precision, Recall.
- **Main Findings:** Target-aware modeling improved state-of-the-art $F1_m$ to `83.1` (`rw`) and `82.5` (`mt`), demonstrating necessity of entity conditioning in political journalism.
- **Limitations:** Exclusively English political news; excludes mixed/contested per-pair targets and cross-document source aggregation.
- **Relevance:** Directly explains why multi-entity Hindi articles defeat non-targeted lexicon classification (`Acc = 0.1818` in our `impact_benchmark_report.md`) and motivates our sentence-window localization (`impact/evidence.py`).
- **DOI:** [https://doi.org/10.18653/v1/2021.eacl-main.142](https://doi.org/10.18653/v1/2021.eacl-main.142)

#### 5.2 *Aspect based Sentiment Analysis in Hindi: Resource Creation and Evaluation* & *A Hybrid Deep Learning Architecture for Sentiment Analysis*
- **Authors:** Md. Shad Akhtar, Asif Ekbal, and Pushpak Bhattacharyya (with Ayush Kumar on COLING '16)
- **Year / Venue:** 2016, *LREC*, 2703–2709; *COLING*, 482–493
- **Research Problem:** Severe lack of annotated entity/aspect-level sentiment resources and models tailored for Hindi morphology and free word order.
- **Proposed Methodology:** Annotated Hindi review benchmark + CRF aspect extraction, SVM sentiment classifiers, and hybrid CNN + MOO-feature SVM models (`COLING '16`).
- **Dataset:** Annotated Hindi product/service reviews covering aspect terms and polarity classes.
- **Evaluation Metrics:** Precision, Recall, F1-score, Classification Accuracy.
- **Main Findings:** Morphological variation and lack of standardized Hindi sentiment lexicons degrade off-the-shelf models unless contextual neural or hybrid feature sets are used.
- **Limitations:** Domain restricted to short e-commerce reviews (single-document, non-news, lacking reporting attribution, indirect framing, or cross-script Hindi–English headlines).
- **Relevance:** Establishes the historical Hindi ABSA baseline and demonstrates why open-domain Hindi news entities (sectors, indices, policy actors) require dedicated news-domain benchmarks.
- **Links:** [ACL Anthology L16-1429](https://aclanthology.org/L16-1429/) / [ACL Anthology C16-1047](https://aclanthology.org/C16-1047/)

---

### Area 6: Cross-Lingual Natural Language Inference (NLI)

#### 6.1 *Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach*
- **Authors:** Wenpeng Yin, Jamaal Hay, and Dan Roth
- **Year / Venue:** 2019, *EMNLP-IJCNLP*, 3914–3923
- **Research Problem:** Evaluating classifiers on unseen label taxonomies without task-specific training examples.
- **Proposed Methodology:** Formulates text classification as textual entailment by pairing input text (premise) with label-specific natural-language hypothesis templates inside pretrained NLI encoders.
- **Dataset:** Topic, Emotion, and Situation benchmarks under partial and fully-unseen label regimes.
- **Evaluation Metrics:** Label-wise F1, Weighted/Macro-F1, Accuracy.
- **Main Findings:** NLI entailment framing transfers zero-shot classification semantics effectively across diverse label definitions without fine-tuning.
- **Limitations:** Highly sensitive to hypothesis phrasing, domain mismatch, and uncalibrated confidence margins across long premises.
- **Relevance:** Provides the zero-shot NLI architecture (`impact/classify.py`) whose hypothesis-template sensitivity and context truncation errors we diagnose in `research/entity_conditioned_nli.md`.
- **DOI:** [https://doi.org/10.18653/v1/D19-1404](https://doi.org/10.18653/v1/D19-1404)

#### 6.2 *XNLI: Evaluating Cross-lingual Sentence Representations* & *Unsupervised Cross-lingual Representation Learning at Scale* (**XLM-RoBERTa**)
- **Authors:** Alexis Conneau et al.
- **Year / Venue:** 2018 (*EMNLP*, 2475–2485); 2020 (*ACL*, 8440–8451)
- **Research Problem:** Zero-shot cross-lingual NLI transfer from English MultiNLI to typologically diverse and low/medium-resource languages including Hindi.
- **Proposed Methodology:** `XNLI` translates dev/test premise–hypothesis pairs across 15 languages; `XLM-R` pretrains deep Transformers on `2.5TB` of CommonCrawl across 100 languages.
- **Dataset:** `XNLI` (7,500 dev/test examples $\times$ 15 languages including Hindi).
- **Evaluation Metrics:** Cross-lingual Classification Accuracy.
- **Main Findings:** `XLM-R` drastically closes cross-lingual transfer gaps vs. `mBERT` on Hindi NLI and NER without parallel dictionaries during pretraining.
- **Limitations:** Hindi `XNLI` comprises translated English sentences (missing authentic Devanagari-English code-mixed prose and South Asian geopolitical entities).
- **Relevance:** Underpins cross-lingual `mDeBERTa-v3-mnli-xnli` hypotheses tested in our framework (with live execution explicitly marked pending due to local `huggingface-hub` incompatibility).
- **DOI:** XNLI [https://doi.org/10.18653/v1/D18-1269](https://doi.org/10.18653/v1/D18-1269) / XLM-R [https://doi.org/10.18653/v1/2020.acl-main.747](https://doi.org/10.18653/v1/2020.acl-main.747)

#### 6.3 *Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI*
- **Authors:** Moritz Laurer, Wouter van Atteveldt, Andreu Casas, and Kasper Welbers
- **Year / Venue:** 2024 (*Political Analysis*, 32(1), 84–100; published online 2023)
- **Research Problem:** Enabling applied computational social scientists to classify political/news corpora accurately with tiny annotated datasets (`< 500` items).
- **Proposed Methodology:** Compares zero-shot and few-shot fine-tuned `BERT-NLI`/`DeBERTa-NLI` models against classical SVMs and logistic regression baselines on specialized political tasks.
- **Dataset:** Eight political communication classification tasks across varying sample regimes.
- **Evaluation Metrics:** Balanced Accuracy, Macro-F1, Learning Curves vs. training size.
- **Main Findings:** NLI-pretrained encoders matched `5,000`-example classical classifiers using `< 500` labeled texts, and zero-shot NLI provided viable baselines when no labels exist.
- **Limitations:** Probability calibration and mixed/multi-label overlap remain challenging without explicit calibration (`Guo et al., 2017`), especially in cross-lingual news transfer.
- **Relevance:** Directly explains why our classical TF-IDF Logistic Regression struggled on `28` training items (`Macro-F1 = 0.4329`) and justifies integrating calibrated `mDeBERTa-v3-base-mnli-xnli` once dependency locks are resolved.
- **DOI:** [https://doi.org/10.1017/pan.2023.20](https://doi.org/10.1017/pan.2023.20)

---

### Area 7: Hindi and Indic NLP

#### 7.1 *IndicNLPSuite: Monolingual Corpora, Evaluation Benchmarks and Pre-trained Multilingual Language Models for Indian Languages*
- **Authors:** Divyanshu Kakwani, Anoop Kunchukuttan, Satish Golla, Gokul N.C., Avik Bhattacharyya, Mitesh M. Khapra, and Pratyush Kumar
- **Year / Venue:** 2020, *Findings of EMNLP*, 4948–4961
- **Research Problem:** Overcoming vocabulary fragmentation and under-representation of 11 Indian languages in general multilingual Transformers.
- **Proposed Methodology:** Releases `IndicCorp` (8.9B tokens), fastText word embeddings, compact `IndicBERT` (ALBERT pretrained natively on Indic scripts), and multi-task `IndicGLUE` evaluation suite.
- **Dataset:** `IndicGLUE` spanning news genre classification, headline prediction, QA, WNLI, COPA, and WikiANN NER across 11 Indic languages.
- **Evaluation Metrics:** Accuracy, F1-score.
- **Main Findings:** Dedicated compact Indic pretraining matches or beats larger generic `mBERT`/`XLM-R` models on multiple Indic NLU tasks with fewer parameters.
- **Limitations:** Trained overwhelmingly on clean native scripts rather than spontaneous Hindi–English code-mixed web/YouTube journalism.
- **Relevance:** Establishes Indic benchmark conventions and underpins `IndicNER` / Indic Sentence-BERT baselines in our clustering and NER benchmarks.
- **DOI:** [https://doi.org/10.18653/v1/2020.findings-emnlp.445](https://doi.org/10.18653/v1/2020.findings-emnlp.445)

#### 7.2 *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages* (**IndicNER**)
- **Authors:** Arnav Mhaske, Harshit Kedia, Sumanth Doddapaneni, Mitesh M. Khapra, Pratyush Kumar, Rudra Murthy, and Anoop Kunchukuttan
- **Year / Venue:** 2023, *ACL*, 10441–10456
- **Research Problem:** Scarcity of large-scale human-verified NER training data across major Indian languages.
- **Proposed Methodology:** Automatic word-alignment NER label projection over the *Samanantar* parallel corpus creating ~400k+ silver-annotated sentences across 11 Indic languages, evaluated on human-annotated gold test splits via fine-tuned `IndicNER` (IndicBERT token classifier).
- **Dataset:** `Naamapadam` (11 Indian languages, `PER`, `ORG`, `LOC` tagset).
- **Evaluation Metrics:** Entity-level Precision, Recall, F1-score.
- **Main Findings:** `IndicNER` exceeds `80` F1 on 7 of 9 evaluated test languages and substantially outperforms zero-shot cross-lingual transfer and generative T5/mT5 baselines.
- **Limitations:** Tagset restricted strictly to `PER`, `ORG`, `LOC`; omits economic sectors, interest rates, commodities, and financial indices (`Gold`, `Sensex`, `Repo Rate`) critical in news OSINT—matching our diagnostic finding where `PER/ORG/LOC`-only extraction scored `0.0000` on `DOMAIN` (`entity_benchmark_report.md`).
- **Relevance:** Validates our Hybrid NER + Domain Dictionary entity resolution design (`entities/extract.py`).
- **DOI:** [https://doi.org/10.18653/v1/2023.acl-long.582](https://doi.org/10.18653/v1/2023.acl-long.582)

#### 7.3 *MuRIL: Multilingual Representations for Indian Languages*
- **Authors:** Simran Khanuja, Diksha Bansal, Sarvesh Mehtani, Savya Khosla, et al.
- **Year / Venue:** 2021, *arXiv preprint arXiv:2103.10730*
- **Research Problem:** Standard multilingual LMs struggle on transliterated Romanized Hindi and code-mixed South Asian text alongside Devanagari.
- **Proposed Methodology:** Pretrains BERT jointly with masked language modeling and translation language modeling (TLM) on 17 Indian languages paired explicitly with machine-transliterated and translated parallel counterparts.
- **Dataset:** Indian Wikipedia/CommonCrawl paired with XTREME/PANX NER, TyDiQA, XNLI, and sentiment benchmarks.
- **Evaluation Metrics:** Accuracy, Exact Match / F1.
- **Main Findings:** Explicit transliteration pretraining markedly improves NER, QA, and retrieval across Indic scripts and Romanized code-mixed inputs relative to `mBERT`.
- **Limitations:** Lacks native NLI cross-encoder head out of the box without fine-tuning on MNLI/XNLI.
- **Relevance:** Directly explains why `hi_en_codemixed` articles (`43.3%` of our kept corpus) pose severe surface-matching and transliteration challenges (`dict_only` Hindi transliteration recall = `0.4872`).
- **DOI:** [https://doi.org/10.48550/arXiv.2103.10730](https://doi.org/10.48550/arXiv.2103.10730)

#### 7.4 *SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets* (**SentiMix**)
- **Authors:** Parth Patwa, Gustavo Aguilar, Sudipta Kar, Suraj Pandey, Srinivas PYKL, Björn Gambäck, Tanmoy Chakraborty, Thamar Solorio, and Amitava Das
- **Year / Venue:** 2020, *SemEval / ACL*, 774–790
- **Research Problem:** Polarity classification in spontaneous Hinglish (Hindi–English) and Spanglish code-mixed text combining mixed orthography and slang.
- **Proposed Methodology:** Shared-task benchmark evaluating BERT/RoBERTa/XLM-R ensembles and transliteration-augmented models over 3-class sentiment (`positive`, `negative`, `neutral`).
- **Dataset:** 20,000 Hinglish tweets + 19,000 Spanglish tweets annotated with word-level language ID and sentence polarity.
- **Evaluation Metrics:** Macro-averaged F1-score, Precision, Recall.
- **Main Findings:** Multilingual transformers with ensemble smoothing achieve top Macro-F1 (`~0.75` on Hinglish), whereas lexical rules degrade sharply under script mixing and sarcasm.
- **Limitations:** Short informal tweet genre rather than multi-paragraph news articles or entity-conditioned targets.
- **Relevance:** Provides empirical precedent for Hinglish code-mixing variance observed in our news RSS/YouTube feeds (`hi_en_codemixed`).
- **DOI:** [https://doi.org/10.18653/v1/2020.semeval-1.100](https://doi.org/10.18653/v1/2020.semeval-1.100)

---

### Area 8: Media Framing and Narrative Analysis

#### 8.1 *The Media Frames Corpus: Annotations of Frames Across Issues*
- **Authors:** Dallas Card, Amber E. Boydstun, Justin H. Gross, Philip Resnik, and Noah A. Smith
- **Year / Venue:** 2015, *ACL-IJCNLP*, 438–444
- **Research Problem:** Operationalizing political science framing theory cleanly at scale so computational models can detect *how* outlets frame issues (e.g., economic vs. security vs. morality) beyond simple pro/con sentiment.
- **Proposed Methodology:** Multi-label issue-generic 15-frame codebook (`Policy Frames Codebook`) + tone annotations across full news articles.
- **Dataset:** Media Frames Corpus (thousands of U.S. news articles across immigration, same-sex marriage, tobacco/smoking).
- **Evaluation Metrics:** Inter-annotator agreement ($\kappa$ / Krippendorff's $\alpha$), multi-label classification F1.
- **Main Findings:** Media bias manifests structurally through frame selection and headline emphasis rather than overt falsehoods, necessitating tone + frame separation.
- **Limitations:** Document/span-level English policy frames; lacks entity-level directed polarity or multi-outlet trust estimation.
- **Relevance:** Grounds our core epistemic distinction: outlet divergence (`Gold` framed `positive` vs. `negative` in US Fed coverage) reflects **legitimate framing plurality**, not misinformation.
- **DOI:** [https://doi.org/10.3115/v1/P15-2072](https://doi.org/10.3115/v1/P15-2072)

#### 8.2 *Modeling Framing in Immigration Discourse on Social Media*
- **Authors:** Julia Mendelsohn, Ceren Budak, and David Jurgens
- **Year / Venue:** 2021, *NAACL-HLT*, 2219–2263
- **Research Problem:** Detecting multi-level political frames (generic policy frames, immigration-specific narratives, episodic vs. thematic) over noisy real-world text.
- **Proposed Methodology:** Fine-tuned `RoBERTa` multi-label frame classifiers paired with socio-demographic discourse analysis (`3,600` train / `450` dev / `450` test splits).
- **Dataset:** Annotated corpus of 4,500 English tweets sampled from Twitter Decahose (2018–2019).
- **Evaluation Metrics:** Per-frame Precision, Recall, F1, Macro-F1.
- **Main Findings:** Contextual Transformers capture nuanced implicit ideological framing far better than lexical keywords, revealing systematic framing asymmetries across user/source groups.
- **Limitations:** Monolingual English; single-post classification without multi-source aggregation.
- **Relevance:** Reinforces why rule-based lexical systems miss framing nuance (`lexicon` vs. annotated framing agreement `0.58–0.70` in our real-world case studies).
- **DOI:** [https://doi.org/10.18653/v1/2021.naacl-main.179](https://doi.org/10.18653/v1/2021.naacl-main.179)

#### 8.3 *Automated Identification of Media Bias in News Articles: An Interdisciplinary Literature Review*
- **Authors:** Felix Hamborg, Karsten Donnay, and Bela Gipp
- **Year / Venue:** 2019, *International Journal on Digital Libraries*, 20, 391–415
- **Research Problem:** Fragmented terminology and ad-hoc heuristics separating NLP bias detectors from communication-science theories of framing, selection bias, and spin.
- **Proposed Methodology:** Interdisciplinary synthesis taxonomy categorizing news bias across event selection, source selection, commission/omission, and word choice/labeling bias.
- **Dataset / Evaluation:** Cross-disciplinary comparative review of datasets and automated bias-detection tools.
- **Main Findings:** Concludes that automated bias detection requires comparing multiple outlets covering the *same event* rather than evaluating isolated single articles, and must avoid falsely declaring one subjective frame "true."
- **Limitations:** Identifies methodological requirements without proposing an online statistical consensus estimator.
- **Relevance:** Validates our multi-outlet event-centered evaluation architecture and our ethical safeguard requiring preservation of contradictory minority evidence and missing-source disclosures (`case_studies_report.md`).
- **DOI:** [https://doi.org/10.1007/s00799-018-0261-y](https://doi.org/10.1007/s00799-018-0261-y)

---

### Area 9: Temporal Disagreement Detection & Label Variation

#### 9.1 *Learning from Disagreement: A Survey* & *The 'Problem' of Human Label Variation: On Ground Truth in Data, Modeling and Evaluation*
- **Authors:** Alexandra N. Uma, Tommaso Fornaciari, Dirk Hovy, Silviu Paun, Barbara Plank, and Massimo Poesio (2021); Barbara Plank (2022)
- **Year / Venue:** 2021, *JAIR*, 72, 1385–1470; 2022, *EMNLP*, 10671–10682
- **Research Problem:** Challenging the pervasive "single ground truth" gold-standard assumption in crowdsourcing and NLP where disagreement is treated solely as annotator error to be adjudicated or discarded.
- **Proposed Methodology:** Distinguishes *noise/spam* from plausible **Human Label Variation (HLV)** (genuine ambiguity, subjectivity, multi-perspectivism), advocating soft-loss distribution training, Dawid–Skene/MACE separation of skill vs. difficulty, and distribution-preserving evaluation (`Uma et al.`); outlines multi-ground-truth data/evaluation reforms (`Plank`).
- **Dataset:** Cross-task survey (NLI, Pos-tagging, Anaphora, Toxicity, Sentiment).
- **Evaluation Metrics:** Soft Cross-Entropy, Jensen–Shannon Divergence (JSD), KL-Divergence, Hard vs. Soft F1 calibration metrics.
- **Main Findings:** Training and evaluating solely against collapsed majority-vote labels erases authentic minority interpretations and hurts model calibration under genuine subjectivity.
- **Limitations:** Focuses primarily on human annotation workflows inside static corpora rather than live, streaming, potentially adversarial news publishers.
- **Relevance:** Provides the core theoretical bridge for our `mixed` consensus class, normalized disagreement entropy $D_{e,k}$, and `SC-v2` uncertainty-gating (preventing genuine outlet disagreement from penalizing source trust).
- **DOI:** Uma et al. [https://doi.org/10.1613/jair.1.12752](https://doi.org/10.1613/jair.1.12752) / Plank [https://doi.org/10.18653/v1/2022.emnlp-main.731](https://doi.org/10.18653/v1/2022.emnlp-main.731)

#### 9.2 *ChaosNLI: What Can We Learn from Collective Human Opinions on Natural Language Inference Data?*
- **Authors:** Yixin Nie, Xiang Zhou, and Mohit Bansal
- **Year / Venue:** 2020, *EMNLP*, 9131–9142
- **Research Problem:** Quantifying irreducible human disagreement entropy in NLI where standard 3-rater majority labels conceal genuine distributional ambiguity.
- **Proposed Methodology:** Collects 100 independent human labels per example across SNLI, MNLI, and Abductive NLI, analyzing Shannon entropy correlates and distribution divergence (JSD/KL) against pretrained Transformers.
- **Dataset:** `ChaosNLI` (4,645 examples $\times$ 100 annotations each).
- **Evaluation Metrics:** Entropy correlation, Jensen–Shannon Divergence (JSD), KL-Divergence, Classification Accuracy on majority vs. high-entropy subsets.
- **Main Findings:** Substantial portions of NLI inputs exhibit genuine high human entropy; large neural models match majority predictions well on low-entropy items but correlate poorly with fine-grained human disagreement distributions (`D`).
- **Limitations:** Crowdsourced English NLI inference rather than temporal news source disagreement.
- **Relevance:** Directly explains why single-point NLI confidence (`c_r`) overstates certainty on ambiguous articles and validates normalizing consensus outputs via disagreement entropy alongside ECE calibration.
- **DOI:** [https://doi.org/10.18653/v1/2020.emnlp-main.734](https://doi.org/10.18653/v1/2020.emnlp-main.734)

#### 9.3 *Statistically Significant Detection of Linguistic Change* & *Continuous Inspection Schemes* (**CUSUM**)
- **Authors:** Vivek Kulkarni, Rami Al-Rfou, Bryan Perozzi, and Steven Skiena (2015); E. S. Page (1954)
- **Year / Venue:** 2015, *ACM WWW*, 625–635; 1954, *Biometrika*, 41(1/2), 100–115
- **Research Problem:** Distinguishing true temporal distributional/semantic regime shifts from random stochastic fluctuations in ordered streams.
- **Proposed Methodology:** Time-series alignment + distributional change-point detection via bootstrapping/z-tests (`Kulkarni et al.`); Cumulative Sum sequential hypothesis charts accumulating deviations $U_t = \max(0, U_{t-1} + x_t - \mu_0)$ to alarm rapidly on mean shifts (`Page`).
- **Dataset:** Google Books N-grams (1900–2009), Twitter longitudinal streams, UK Hansard (`Kulkarni`); Industrial quality control theory (`Page`).
- **Evaluation Metrics:** Mean Reciprocal Rank, Detection Latency / Average Run Length (ARL), False Discovery Rate.
- **Main Findings:** Sequential change-point detectors spot abrupt regime transitions orders of magnitude faster than passive moving-average smoothing without incurring constant false alarms under normal variance.
- **Limitations:** Semantic drift trackers (`Kulkarni`) require multi-year high-frequency corpora; pure CUSUM requires tuning expected noise margin $\mu_{\text{err}}$.
- **Relevance:** Directly explains `SC-v1`'s 5-event detection lag on sudden source corruption (`t = 0.90 -> 0.40`) and justifies `SC-v2`'s CUSUM detector reducing betrayal lag cleanly (`adversarial_trust_trajectory.png`).
- **DOI:** Kulkarni et al. [https://doi.org/10.1145/2736277.2741627](https://doi.org/10.1145/2736277.2741627) / Page [https://doi.org/10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100)

---

### Area 10: Adversarial Robustness in Information Aggregation

#### 10.1 *Towards Data Poisoning Attacks in Crowd Sensing Systems* (**DDPA**)
- **Authors:** Chenglin Miao, Qi Li, Houping Xiao, Wenjun Jiang, Mengdi Huai, and Lu Su
- **Year / Venue:** 2018, *ACM MobiHoc*, 111–120
- **Research Problem:** Demonstrating and formalizing how strategic attackers subvert weighted truth discovery algorithms that assign high reliability to historically accurate sources.
- **Proposed Methodology:** Formulates Disguised Data Poisoning Attacks (`DDPA`) optimizing attack utility (availability/targeted drift) subject to stealth constraints on worker weight evolution, enabling adversaries to build legitimate reputation ("trust milking") before skewing target objects.
- **Dataset:** Synthetic streams (`SynData`), real `Emotion` sentiment dataset, and Meteorological weather datasets.
- **Evaluation Metrics:** MSE / Estimation Error, Attack Success Rate, Source Weight Retention Duration.
- **Main Findings:** Conventional weighted TD estimators (CRH, CATD, TruthFinder baselines) can be maximally skewed while adversaries evade weight penalties via intermittent disguised honesty—exact mechanics we formalized as "trust-milking" and Echo-Chamber Capture (`Proposition 1`).
- **Limitations:** Evaluates continuous crowd-sensing values assuming attackers can compute gradients or optimize utility knowing system parameters.
- **Relevance:** Directly motivates testing `SC-v1` and `SC-v2` against sudden betrayal, inconsistent historical reliability, and coordinated factions—revealing our observed empirical vulnerability when uncorrelated majorities overpower a trusted minority.
- **DOI:** [https://doi.org/10.1145/3209582.3209594](https://doi.org/10.1145/3209582.3209594)

#### 10.2 *Crowdsourcing Under Data Poisoning Attacks: A Comparative Study*
- **Authors:** Farnaz Tahmasebian, Li Xiong, Mani Sotoodeh, and Vaidy S. Sunderam
- **Year / Venue:** 2020, *DBSec XXXIV* (Springer LNCS), 310–332
- **Research Problem:** Systematic head-to-head stress comparison of truth-inference algorithms (Majority Vote, Dawid–Skene, Mean/Median, Bayesian variants) under random, targeted, and coordinated worker poisoning attacks.
- **Proposed Methodology:** Unified threat taxonomy varying malicious worker ratio, task redundancy, and attack collusion strategies.
- **Dataset:** Synthetic simulation streams + real crowdsourced multi-class benchmarks (sentiment, entity/relevance annotation).
- **Evaluation Metrics:** Task Accuracy, Robustness Degradation Ratio across varying malicious worker fractions.
- **Main Findings:** Probabilistic EM (`Dawid–Skene`) survives independent/invertible errors cleanly, whereas intelligent targeted/coordinated poisoning creates non-linear collapse thresholds once colluding mass exceeds redundancy margins.
- **Limitations:** Assumes batch post-hoc aggregation over crowdsourcing microtasks rather than streaming temporal trust with textual syndication and quarantine hysteresis.
- **Relevance:** Directly informs our adversarial sweep experimental design varying `adversarial_ratio`, `duplication_ratio`, and `source_correlation`, explaining why offline batch `Dawid–Skene` scored `1.000` on stationary systematic flips yet collapsed to `0.259` under syndicated duplication.
- **DOI:** [https://doi.org/10.1007/978-3-030-49669-2_18](https://doi.org/10.1007/978-3-030-49669-2_18)

---

## 3. Literature Comparison Matrix

| Study (Year) | Area | Signal / Text Setting | Temporal Model | Copy / Correlation | Genuine `Mixed` / Contestation | Cold-Start Handling | Adversarial / Poisoning Focus | Primary Metrics |
|---|---|---|---|---|---|---|---|---|
| **Dawid & Skene (1979)** | 3, 9 | Discrete categorical | Static batch EM | Assumed independent | Collapses / latent noise | Unregularized counts | Learns polarity flip confusion | Likelihood / Accuracy |
| **Yin et al. / TruthFinder (2008)** | 1, 3 | Web fact strings | Static iterative | Heuristic implication | Single truth only | Fixed initial trust | Indirectly downweights errors | Precision / Runtime |
| **Dong et al. / AccuCopy (2009a/b)** | 4 | Database tuples | Static & HMM | Bayesian copy graph | Single truth only | Pairwise history needed | Mitigates copied falsehoods | Precision / Recall |
| **Pasternack & Roth / LCA (2013)** | 2 | Structured claims | Static batch EM | Optional claim priors | Probabilistic `Lie`/`Guess` | Uniform priors | Separates honest error vs. lie | Accuracy / Error rate |
| **Li et al. / CRH (2014)** | 1 | Heterogeneous data | Static optimization | Assumed independent | Single truth only | Equal init weight | Robust M-estimator loss | Error / MAE / RMSE |
| **Li et al. / CATD (2015)** | 2 | Long-tail tuples | Static batch | Assumed independent | Single truth only | $\chi^2$ CI shrinkage | Prevents sparse outlier hijacking | MAE / RMSE / Error |
| **Zhi et al. / Truth Existence (2015)** | 1 | Multi-source tuples | Static PGM | Independent priors | Separates *no-truth* vs *has-truth* | Unsupervised score | Filters unanswerable queries | Precision / Source error |
| **Li et al. / DynaTD (2015)** | 2 | Dynamic time-series | Online $\lambda^{\Delta t}$ smooth | Assumed independent | Single evolving value | Decay init | Gradual reliability drift | MAE / RMSE / Time |
| **Miao et al. / DDPA (2018)** | 10 | Crowd sensing | Dynamic iterative | Colluding attackers | Single target truth | Exploitation via laundering | Strategic disguised poisoning | MSE / Attack utility |
| **Tahmasebian et al. (2020)** | 10 | Crowdsourced tasks | Static batch comparison | Coordinated workers | Single target truth | Redundancy sweep | Random vs. targeted vs. collusive | Task Acc / Degradation |
| **Hamborg & Donnay / NewsMTSC (2021)** | 5, 8 | English political news | Single-article | N/A | Target sentiment only | N/A | N/A | Macro-F1 (`82.5–83.1`) |
| **Kakwani / Mhaske (`IndicNER`, `20–23`)** | 7 | Indic corpora (`11` langs) | Static | N/A | Single tag/class | N/A | N/A | Entity F1 (`>80` on `7/9`) |
| **Uma et al. / Plank / `ChaosNLI` (`20–22`)** | 6, 9 | Crowd NLP annotations | Static distributions | Correlated annotator skill | Preserves HLV / entropy | Annotator-level priors | Separates spam vs. ambiguity | JSD / Soft F1 / Entropy |
| **`Sacred Consensus v1` (Current System)** | 1–10 | Hindi/code-mixed OSINT | Event-level EMA ($\alpha=0.15$) | URL norm + text `hybrid_body_guard` (`1/m`) | `mixed` via entropy ($D \ge 0.65$) | Flat `0.50` (`watchlist`) | Quarantine (`<0.40`, trapdoor bug) | Acc / F1 / MAE / ECE / Boot CI |
| **`Sacred Consensus v2` (Candidate)** | 1–10 | Hindi/code-mixed OSINT | Continuous $2^{-\Delta\tau/H}$ + CUSUM | Text `1/m` + $(1-D)$ gating | Polarity-aware $D$ + bipolar rule | Beta $(\alpha_0=2,\beta_0=3)$ LCB | Shadow probation + hysteresis | Acc / F1 / ECE / FQR / TTR |

---

## 4. Critical Synthesis: Established Knowledge, Genuine Research Gaps & Unresolved Claims

### 4.1 What Is Already Well Established

1. **Expectation-Maximization and Optimization TD Outperform Majority Voting Under Independent Noise:** Dawid & Skene (1979), TruthFinder (2008), CRH (2014), and LCA (2013) rigorously prove that source weighting beats majority voting when sources exhibit heterogeneous, stationary, conditionally independent error profiles.
2. **Long-Tail Shrinkage and Copying Discounting Are Essential Structural Regularizers:** CATD (2015) establishes that unregularized weights overfit low-count cold-start sources, while Dong et al. (2009) establish that failing to discount copied sources causes low-accuracy cascades.
3. **Human Label Variation and Target Conditioning Are Fundamental in Subjective News:** Uma et al. (2021), Plank (2022), Card et al. (2015), and Hamborg & Donnay (2021) establish that political/news subjectivity creates legitimate label variation that is corrupted by single-truth forced collapse and non-entity-targeted classification.
4. **Reputation-Weighted Aggregation Is Gameable Under Strategic Collusion:** Miao et al. (2018) and Tahmasebian et al. (2020) establish mathematically and empirically that adaptive weight schemes suffer reputation laundering and targeted collusion collapse once adversarial mass crosses redundancy bounds.

### 4.2 Genuine Structurally Unaddressed Problems (Not Mere "Unexplored Combinations")

We explicitly avoid claiming novelty merely because existing tools have not been wired together on Hindi text. Instead, our systematic synthesis identifies **four deep structural gaps** in the underlying mathematical and empirical literature:

1. **Absence of a Unified Truth-vs.-Contestation Objective When NLI Observers Proxy Publisher Framing:**
   Classical TD treats divergence exclusively as *source error* (Dawid–Skene, CRH) or *unanswerable absence* (Zhi et al., 2015). Human Label Variation research (Uma et al., 2021; Plank, 2022) preserves *item-level* entropy across crowd workers, assuming workers do not experience temporal poisoning or adversarial coordination. Neither body of work models a streaming setting where: (a) genuine bipolar contestation (`mixed`) is an authentic outcome, (b) penalizing outlets during genuine contestation harms truthful reporters (**contestation-induced trust erosion**, verified empirically by `SC-v1` FQR = `0.60`), and (c) binary Shannon normalization exhibits a geometric threshold paradox ($1.0/\log_2 3 = 0.6309 < 0.65$) masking maximum 50/50 conflict.
2. **Decoupling Text-Observable Wire Copying from Non-Verbatim Behavioral Echo Chambers:**
   `AccuCopy` (Dong et al., 2009) detects copying purely from cross-event label collisions—failing on breaking news and cold-start items where history is empty. Conversely, text-similarity deduplicators (`MinHash`, `SimHash`, TF-IDF `hybrid_body_guard`) eliminate verbatim wire floods on *single events*, yet fail completely when correlated blocs paraphrase headlines or adopt shared partisan stances (`coordinated_behavior` dropped `SC-v1` to `0.694`, and `truthful_minority` dropped `SC-v1` to `0.300 ± 0.073`, significantly *worse* than majority vote). Bridging **intra-event prose copying** with **cross-event residual editorial dependency** remains mathematically open.
3. **Confused Error Attribution Under Imperfect Multilingual Upstream NLP Cascades:**
   Standard TD assumes an outlet's observed label accurately reflects the outlet's assertion. In Hindi/code-mixed OSINT (`43.3%` Hinglish in our corpus), lexicon and rule-based impact extraction misses multi-entity contrast (`Acc = 0.1818`), and domain OOV gaps erase named actors (`58` OOV misses; deployable E2E `F1 = 0.1087`). Classical source reliability updates attribute *upstream NLP errors* (truncation, wrong entity attribution, domain vocabulary gaps) falsely to *news outlet untrustworthiness*, distorting downstream source credibility rankings.
4. **Non-Ergodic Quarantine Traps vs. Fast Corruption Detection in Streaming OSINT:**
   Online evolutionary algorithms (`DynaTD`, Li et al., 2015) smooth continuous signals like temperatures via temporal priors, whereas discrete news credibility governance must detect abrupt editorial compromise rapidly (`Page, 1954` CUSUM) while preventing absorbing quarantine barriers (`n_recover = infinity` under production ingestion filtering) and hysteresis oscillation near cutoff thresholds.

### 4.3 Concrete Contributions of Our Proposed Methodology

1. **Formal Audit & Mathematical Resolution (`SC-v1` vs. `SC-v2`):** We provide both an order-invariant, event-level implementation (`consensus/aggregate.py`) and an exact formal critique exposing Theorem 1 (Label–Score Sign Contradiction), the `0.6309` Bipolar Paradox, Ingestion Trapdoor irreversibility, and Proposition 1 (Echo-Chamber Capture)—paired with `SC-v2` combining unified belief averaging, Beta-LCB weights, polarity-aware disagreement, $(1-D)\gamma$ gated updates, CUSUM alarms, and shadow probation hysteresis.
2. **Real Corpus + Fair Multi-Baseline & Clustered Statistical Benchmarking:** We construct a provenanced 593-article real Hindi/code-mixed corpus, isolate upstream cascade attribution (`Conditions A–E`), benchmark `SC-v1`/`SC-v2` fairly against Dawid–Skene, TruthFinder, CRH, Confidence-Weighted, and Majority Voting, and enforce anti-pseudo-replication via event/article-clustered bootstrap and Holm–Bonferroni correction.

### 4.4 Open Claims Requiring Further Investigation (Unproven Hypotheses)

The following claims remain **unresolved / unproven** based on evidence currently available in our repository and literature:
1. **Superiority of Sacred Consensus on Large-Scale Real Hindi News:** Our real curated benchmark (`N = 24`) lacked statistical power after Holm–Bonferroni correction ($p \in [0.0781, 0.5000]$); larger multi-annotator real corpora with verified Cohen's $\kappa$ / Krippendorff's $\alpha$ are required to test real-world gains over `CRH` and `TruthFinder`.
2. **Effectiveness of Neural Cross-Lingual NLI / IndicNER Cascades Live End-to-End:** Whether replacing lexical rules with `mDeBERTa-v3-base-mnli-xnli` + `IndicNER` + Hindi SBERT resolves the `+0.7917` impact and `+0.6327` entity propagation bottlenecks observed in Conditions C–E remains **untested** due to offline dependency version conflicts (`huggingface-hub==1.33.0`).
3. **Solution to Non-Copy Correlated Echo Chambers & Truthful Minority Dissent:** Neither `SC-v1` (`0.300 ± 0.073`, FQR `0.60`) nor `SC-v2` (`0.385`, FQR `0.20`) solves non-verbatim correlated majority dominance; explicit cross-event editorial graph orthogonalization (combining `AccuCopy`-style dependency inference with `SC-v2` belief updates) requires future design and validation.
4. **Adaptive Decay Half-Life & Sybil Resistance at Web Scale:** Whether continuous-time shrinkage ($\lambda = 2^{-\Delta\tau / H}$) and Beta-LCB defend against coordinated multi-week Sybil campaigns on live streaming news requires longitudinal multi-month evaluation beyond our 55-event synthetic horizon.

---

## 5. Verifiable References

1. **Akhtar, M. S., Ekbal, A., & Bhattacharyya, P. (2016).** Aspect based sentiment analysis in Hindi: Resource creation and evaluation. *LREC 2016*, 2703–2709. [https://aclanthology.org/L16-1429/](https://aclanthology.org/L16-1429/)
2. **Akhtar, M. S., Kumar, A., Ekbal, A., & Bhattacharyya, P. (2016).** A hybrid deep learning architecture for sentiment analysis. *COLING 2016*, 482–493. [https://aclanthology.org/C16-1047/](https://aclanthology.org/C16-1047/)
3. **Bagga, A., & Baldwin, B. (1998).** Algorithms for scoring coreference chains. *LREC 1998 Workshop on Linguistic Coreference*, 563–566.
4. **Broder, A. Z. (1997).** On the resemblance and containment of documents. *Proceedings of IEEE SEQUENCES '97*, 21–29. [https://ieeexplore.ieee.org/document/666900](https://ieeexplore.ieee.org/document/666900)
5. **Card, D., Boydstun, A. E., Gross, J. H., Resnik, P., & Smith, N. A. (2015).** The Media Frames Corpus: Annotations of frames across issues. *ACL-IJCNLP 2015*, 438–444. [https://doi.org/10.3115/v1/P15-2072](https://doi.org/10.3115/v1/P15-2072)
6. **Charikar, M. S. (2002).** Similarity estimation techniques from rounding algorithms. *ACM STOC '02*, 380–388. [https://dl.acm.org/doi/10.1145/509907.509965](https://dl.acm.org/doi/10.1145/509907.509965)
7. **Conneau, A., Rinott, R., Lample, G., Williams, A., Bowman, S., Schwenk, H., & Stoyanov, V. (2018).** XNLI: Evaluating cross-lingual sentence representations. *EMNLP 2018*, 2475–2485. [https://doi.org/10.18653/v1/D18-1269](https://doi.org/10.18653/v1/D18-1269)
8. **Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020).** Unsupervised cross-lingual representation learning at scale. *ACL 2020*, 8440–8451. [https://doi.org/10.18653/v1/2020.acl-main.747](https://doi.org/10.18653/v1/2020.acl-main.747)
9. **Dawid, A. P., & Skene, A. M. (1979).** Maximum likelihood estimation of observer error-rates using the EM algorithm. *Journal of the Royal Statistical Society: Series C (Applied Statistics)*, 28(1), 20–28. [https://doi.org/10.2307/2346806](https://doi.org/10.2307/2346806)
10. **Dong, X. L., Berti-Équille, L., & Srivastava, D. (2009a).** Integrating conflicting data: The role of source dependence. *PVLDB*, 2(1), 550–561. [https://doi.org/10.14778/1687627.1687689](https://doi.org/10.14778/1687627.1687689)
11. **Dong, X. L., Berti-Équille, L., & Srivastava, D. (2009b).** Truth discovery and copying detection in a dynamic world. *PVLDB*, 2(1), 562–573. [https://doi.org/10.14778/1687627.1687690](https://doi.org/10.14778/1687627.1687690)
12. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** On calibration of modern neural networks. *ICML 2017*, PMLR, 1321–1330.
13. **Hamborg, F., & Donnay, K. (2021).** NewsMTSC: A dataset for (multi-)target-dependent sentiment classification in political news articles. *EACL 2021*, 1663–1675. [https://doi.org/10.18653/v1/2021.eacl-main.142](https://doi.org/10.18653/v1/2021.eacl-main.142)
14. **Hamborg, F., Donnay, K., & Gipp, B. (2019).** Automated identification of media bias in news articles: An interdisciplinary literature review. *International Journal on Digital Libraries*, 20, 391–415. [https://doi.org/10.1007/s00799-018-0261-y](https://doi.org/10.1007/s00799-018-0261-y)
15. **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
16. **Hubert, L., & Arabie, P. (1985).** Comparing partitions. *Journal of Classification*, 2(1), 193–218.
17. **Kakwani, D., Kunchukuttan, A., Golla, S., N.C., G., Bhattacharyya, A., Khapra, M. M., & Kumar, P. (2020).** IndicNLPSuite: Monolingual corpora, evaluation benchmarks and pre-trained multilingual language models for Indian languages. *Findings of EMNLP 2020*, 4948–4961. [https://doi.org/10.18653/v1/2020.findings-emnlp.445](https://doi.org/10.18653/v1/2020.findings-emnlp.445)
18. **Khanuja, S., Bansal, D., Mehtani, S., Khosla, S., et al. (2021).** MuRIL: Multilingual representations for Indian languages. *arXiv:2103.10730*. [https://doi.org/10.48550/arXiv.2103.10730](https://doi.org/10.48550/arXiv.2103.10730)
19. **Kulkarni, V., Al-Rfou, R., Perozzi, B., & Skiena, S. (2015).** Statistically significant detection of linguistic change. *ACM WWW 2015*, 625–635. [https://doi.org/10.1145/2736277.2741627](https://doi.org/10.1145/2736277.2741627)
20. **Laurer, M., van Atteveldt, W., Casas, A., & Welbers, K. (2024).** Less annotating, more classifying: Addressing the data scarcity issue of supervised machine learning with deep transfer learning and BERT-NLI. *Political Analysis*, 32(1), 84–100. [https://doi.org/10.1017/pan.2023.20](https://doi.org/10.1017/pan.2023.20)
21. **Li, Q., Li, Y., Gao, J., Zhao, B., Fan, W., & Han, J. (2014).** Resolving conflicts in heterogeneous data by truth discovery and source reliability estimation. *ACM SIGMOD '14*, 1187–1198. [https://doi.org/10.1145/2588555.2610509](https://doi.org/10.1145/2588555.2610509)
22. **Li, Q., Li, Y., Gao, J., Su, L., Zhao, B., Demirbas, M., Fan, W., & Han, J. (2015).** A confidence-aware approach for truth discovery on long-tail data. *PVLDB*, 8(4), 425–436. [https://www.vldb.org/pvldb/vol8/p425-li.pdf](https://www.vldb.org/pvldb/vol8/p425-li.pdf)
23. **Li, Y., Li, Q., Gao, J., Su, L., Zhao, B., Fan, W., & Han, J. (2015).** On the discovery of evolving truth. *ACM SIGKDD '15*, 675–684. [https://doi.org/10.1145/2783258.2783277](https://doi.org/10.1145/2783258.2783277)
24. **Li, Y., Gao, J., Meng, C., Li, Q., Su, L., Zhao, B., Fan, W., & Han, J. (2016).** A survey on truth discovery. *ACM SIGKDD Explorations Newsletter*, 17(2), 1–16. [https://doi.org/10.1145/2897350.2897352](https://doi.org/10.1145/2897350.2897352)
25. **McNemar, Q. (1947).** Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
26. **Mendelsohn, J., Budak, C., & Jurgens, D. (2021).** Modeling framing in immigration discourse on social media. *NAACL-HLT 2021*, 2219–2263. [https://doi.org/10.18653/v1/2021.naacl-main.179](https://doi.org/10.18653/v1/2021.naacl-main.179)
27. **Mhaske, A., Kedia, H., Doddapaneni, S., Khapra, M. M., Kumar, P., Murthy, R., & Kunchukuttan, A. (2023).** Naamapadam: A large-scale named entity annotated data for Indic languages. *ACL 2023*, 10441–10456. [https://doi.org/10.18653/v1/2023.acl-long.582](https://doi.org/10.18653/v1/2023.acl-long.582)
28. **Miao, C., Li, Q., Xiao, H., Jiang, W., Huai, M., & Su, L. (2018).** Towards data poisoning attacks in crowd sensing systems. *ACM MobiHoc '18*, 111–120. [https://doi.org/10.1145/3209582.3209594](https://doi.org/10.1145/3209582.3209594)
29. **Nie, Y., Zhou, X., & Bansal, M. (2020).** What can we learn from collective human opinions on natural language inference data? *EMNLP 2020*, 9131–9142. [https://doi.org/10.18653/v1/2020.emnlp-main.734](https://doi.org/10.18653/v1/2020.emnlp-main.734)
30. **Page, E. S. (1954).** Continuous inspection schemes. *Biometrika*, 41(1/2), 100–115. [https://doi.org/10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100)
31. **Pasternack, J., & Roth, D. (2013).** Latent credibility analysis. *ACM WWW 2013*, 1009–1020. [https://doi.org/10.1145/2488388.2488476](https://doi.org/10.1145/2488388.2488476)
32. **Patwa, P., Aguilar, G., Kar, S., Pandey, S., PYKL, S., Gambäck, B., Chakraborty, T., Solorio, T., & Das, A. (2020).** SemEval-2020 Task 9: Overview of sentiment analysis of code-mixed tweets. *SemEval 2020*, 774–790. [https://doi.org/10.18653/v1/2020.semeval-1.100](https://doi.org/10.18653/v1/2020.semeval-1.100)
33. **Plank, B. (2022).** The 'problem' of human label variation: On ground truth in data, modeling and evaluation. *EMNLP 2022*, 10671–10682. [https://doi.org/10.18653/v1/2022.emnlp-main.731](https://doi.org/10.18653/v1/2022.emnlp-main.731)
34. **Reimers, N., & Gurevych, I. (2020).** Making monolingual sentence embeddings multilingual using knowledge distillation. *EMNLP 2020*, 4512–4525. [https://doi.org/10.18653/v1/2020.emnlp-main.365](https://doi.org/10.18653/v1/2020.emnlp-main.365)
35. **Strehl, A., & Ghosh, J. (2002).** Cluster ensembles — A knowledge reuse framework for combining multiple partitions. *Journal of Machine Learning Research (JMLR)*, 3, 583–617.
36. **Tahmasebian, F., Xiong, L., Sotoodeh, M., & Sunderam, V. S. (2020).** Crowdsourcing under data poisoning attacks: A comparative study. *DBSec XXXIV (LNCS)*, Springer, 310–332. [https://doi.org/10.1007/978-3-030-49669-2_18](https://doi.org/10.1007/978-3-030-49669-2_18)
37. **Uma, A. N., Fornaciari, T., Hovy, D., Paun, S., Plank, B., & Poesio, M. (2021).** Learning from disagreement: A survey. *Journal of Artificial Intelligence Research (JAIR)*, 72, 1385–1470. [https://doi.org/10.1613/jair.1.12752](https://doi.org/10.1613/jair.1.12752)
38. **Waguih, D. A., & Berti-Équille, L. (2014).** Truth discovery algorithms: An experimental evaluation. *QCRI Technical Report / arXiv:1409.6428*. [https://doi.org/10.48550/arXiv.1409.6428](https://doi.org/10.48550/arXiv.1409.6428)
39. **Yin, W., Hay, J., & Roth, D. (2019).** Benchmarking zero-shot text classification: Datasets, evaluation and entailment approach. *EMNLP-IJCNLP 2019*, 3914–3923. [https://doi.org/10.18653/v1/D19-1404](https://doi.org/10.18653/v1/D19-1404)
40. **Yin, X., Han, J., & Yu, P. S. (2007/2008).** Truth discovery with multiple conflicting information providers on the web. *ACM SIGKDD '07*, 1045–1049 ([https://doi.org/10.1145/1281192.1281309](https://doi.org/10.1145/1281192.1281309)) / *IEEE TKDE*, 20(6), 796–808 ([https://doi.org/10.1109/TKDE.2007.190745](https://doi.org/10.1109/TKDE.2007.190745)).
41. **Zhi, S., Zhao, B., Tong, W., Gao, J., Yu, D., Ji, H., & Han, J. (2015).** Modeling truth existence in truth discovery. *ACM SIGKDD '15*, 1543–1552. [https://doi.org/10.1145/2783258.2783339](https://doi.org/10.1145/2783258.2783339)
