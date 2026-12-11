# Existing Methodology Analysis

This document formalizes the exact algorithms, mathematical definitions, hyperparameters, and structural assumptions currently implemented across the Hindi OSINT Entity Impact Pipeline, and identifies stage-specific algorithmic limitations.

---

## 1. Ingestion & Deduplication ([`ingestion/`](file:///d:/Projects/ERI/OSINT/ingestion/common.py))

### 1.1 Implemented Mechanism
- **Connectors:**
  - `news_rss.py`: RSS parsing via `feedparser` (14 news feeds in `feeds.json`, 2 official blogs in `official_blogs.json`); retries `MAX_RETRIES = 3`, `BACKOFF_BASE = 2.0`.
  - `gdelt_api.py`: GDELT 2.0 Doc API (`mode=ArtList`, `sourcelang:hin`, `maxrecords <= 250`).
  - `youtube_rss.py`: YouTube channel Atom feeds + `youtube_transcript_api.get_transcript(..., languages=["hi", "en"])`.
  - `reddit.py`: Public Reddit JSON endpoints for 4 subreddits (`india`, `IndiaSpeaks`, `IndianStockMarket`, `hindi`).
- **Deduplication & Outlet Parsing:**
  - Payload hash: `content_hash = SHA256(f"{title}|{link}")` ([`ingestion/common.py#L18-L21`](file:///d:/Projects/ERI/OSINT/ingestion/common.py#L18-L21)).
  - Outlet extraction: `urlparse(source_id).netloc.lower()`, stripping leading `www.` ([`ingestion/common.py#L24-L34`](file:///d:/Projects/ERI/OSINT/ingestion/common.py#L24-L34)).
- **Pre-Ingestion Quarantine Gate:**
  - If `SourceProfile.status == "blocked"` for `outlet`, the post is inserted with `status = "quarantined"` instead of `"pending"` ([`ingestion/common.py#L151-L153`](file:///d:/Projects/ERI/OSINT/ingestion/common.py#L151-L153)).

### 1.2 Algorithmic Limitations
- **URL-based syndication blindness:** Identical PTI/ANI wire articles republished by different outlets have distinct `title|link` pairs and distinct `netloc` hosts, passing `content_hash` deduplication as independent reports.
- **Subdomain fragmentation:** `hindi.news18.com` and `news18.com`, or `www.bbc.com` and `bbc.co.uk`, resolve to separate `outlet` strings; `feeds.google.com` / `news.google.com` redirects can attribute third-party articles to `news.google.com`.
- **Irreversible quarantine gate:** Dropping `blocked` outlets into `status = "quarantined"` at ingestion prevents downstream observation of recovery or false-positive correction.

---

## 2. Preprocessing & Language Filtering ([`preprocessing/clean.py`](file:///d:/Projects/ERI/OSINT/preprocessing/clean.py))

### 2.1 Implemented Mechanism
- **Cleaning (`clean_text`):** Unescapes HTML entities (`html.unescape`), strips `<[^>]+>` tags, collapses whitespace.
- **Deduplication:** Computes `cleaned_text_hash = SHA256(cleaned_text)` and checks against both `seen_hashes_in_batch` and `RawPost.cleaned_text_hash`.
- **Language Filter (`is_hindi_or_codemixed`):**
  - Default `OSINT_LANGUAGES = {"hi"}`.
  - Checks `langdetect.detect_langs(text)` for any language in `target_langs`; if `"hi"` is in `target_langs` and `DEVANAGARI_REGEX` (`[\u0900-\u097F]`) matches, accepts `mr`, `ne`, or `en` detections (and falls back to accepting Devanagari text if `LangDetectException` occurs).

### 2.2 Algorithmic Limitations
- **Exact-match-only text deduplication:** A single whitespace-normalized word difference (e.g., an outlet prefix `"नई दिल्ली:"`, timestamp tag, or trailing disclaimer `"यह भी पढ़ें..."`) produces a completely different SHA-256 hash. No MinHash/SimHash/cosine near-duplicate detection exists.
- **Unseeded stochastic `langdetect`:** `DetectorFactory.seed` is unset, causing non-deterministic language filtering on short titles or mixed-script posts.
- **No boilerplate / syndication header stripping:** Outlet datelines and boilerplate degrade downstream embedding similarity and NLI classification.

---

## 3. Event Clustering ([`clustering/embed.py`](file:///d:/Projects/ERI/OSINT/clustering/embed.py), [`clustering/cluster.py`](file:///d:/Projects/ERI/OSINT/clustering/cluster.py))

### 3.1 Implemented Mechanism
- **Embedding:** `l3cube-pune/hindi-sentence-bert-nli` encodes `cleaned_text` in batches (`DEFAULT_BATCH_SIZE = 32`, `128` on CUDA).
- **Incremental Assignment (`assign_to_existing_centroids`):**
  - Computes existing event centroids as arithmetic mean $\mu_e = \frac{1}{|C_e|} \sum_{i \in C_e} \mathbf{v}_i$ of linked post embeddings.
  - Assigns each unassigned post $j$ to $\arg\max_e \cos(\mathbf{v}_j, \mu_e)$ if $\max_e \cos(\mathbf{v}_j, \mu_e) \ge \tau_{\text{sim}} = 0.78$.
- **New Event Discovery (`_cluster_new_posts`):**
  - Dimensionality reduction: UMAP (`n_neighbors=5`, `n_components=5`, `metric="cosine"`, `random_state=42`, dynamically clamped for small $N$).
  - Density clustering: HDBSCAN (`min_cluster_size=3`, `metric="euclidean"` on UMAP coordinates). Noise points (`label == -1`) are discarded.
  - Representative text selection: Post in cluster maximizing cosine similarity to the cluster centroid $\mu_e$.

### 3.2 Algorithmic Limitations
- **No temporal windowing in clustering:** A recurring topic (e.g., `"आरबीआई ने रेपो रेट पर फैसला लिया"`) published months apart has high embedding similarity and can be merged into a single stale event, corrupting temporal narrative drift and inflating cross-time consensus.
- **Silent drop of 1–2 post events:** Because `HDBSCAN_MIN_CLUSTER_SIZE = 3`, genuine breaking events reported by only 1 or 2 outlets (or cold-start niche outlets) are classified as noise (`-1`) or skipped (`len < 3`), preventing evaluation of minority or low-coverage reporting.
- **Static `representative_text` & unnormalized incremental centroids:** Incremental attachment does not re-normalize $\mu_e$ or update `representative_text`, and centroid drift can gradually absorb unrelated topics.
- **Fixed `UMAP` + `HDBSCAN` on small batches:** In incremental runs, if only 3–10 leftover posts arrive, `UMAP` collapses manifold structure and fails to separate distinct events.

---

## 4. Entity Extraction & Resolution ([`entities/extract.py`](file:///d:/Projects/ERI/OSINT/entities/extract.py))

### 4.1 Implemented Mechanism
- **NER:** `ai4bharat/IndicNER` (fallback `mirfan899/hindi-roberta-ner`) with `aggregation_strategy="simple"` run on unique texts (`representative_text` + linked `cleaned_text`) per event.
- **Dictionary Resolution (`resolve_entity`):**
  1. Exact lowercase match in `alias_map` (from `entities/entity_dict.json`).
  2. Pre-compiled boundary-safe regex `compile_alias_matcher` (longest-first).
  3. Length-guarded substring fallback (`len(word) >= 4` in `alias` or `len(alias) >= 5` in `word`).
- **Scope:** Outputs event-level pairs `(event_id, entity_id)` into `event_entities` and logs frequent unmatched mentions (`min_count=2`, `top_n=50`) to `entities/discovered_candidates.json`.

### 4.2 Algorithmic Limitations
- **Event-level entity propagation:** Extracting entities across the union of all posts in an event means an entity mentioned by only 1 of 5 outlets is still evaluated against all 5 outlets in `impact/classify.py`, generating spurious NLI predictions on articles that never mention the entity.
- **No morphological/inflectional normalization or entity disambiguation:** Hindi oblique/plural case forms (`किसानों`, `बैंकों`, `सरकारों`) or polysemous names (`टाटा`, `रिलायंस`, `बैंक`) rely on substring fallback in unsorted dict order.
- **Closed-world dictionary dependency:** Entities absent from `entity_dict.json` are completely ignored by downstream impact and consensus stages.

---

## 5. Impact Classification ([`impact/classify.py`](file:///d:/Projects/ERI/OSINT/impact/classify.py), [`impact/evidence.py`](file:///d:/Projects/ERI/OSINT/impact/evidence.py))

### 5.1 Implemented Mechanism
- **Model:** Zero-shot NLI via `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (`multi_label=False` default).
- **Hypothesis Template:** `f"इस घटना का {entity.canonical_name} पर {{}} प्रभाव है।"` with candidate labels `["सकारात्मक", "नकारात्मक", "तटस्थ"]` mapped to `{"positive", "negative", "neutral"}`.
- **Output:** Stores top-1 `impact_label` and its softmax probability `confidence` per `(event_id, entity_id, source_id)` (deduplicated by `post.source_id`).
- **Evidence Extraction (`impact/evidence.py`):** Regex sentence split on `[।.?!]` or `\n+`; returns first sentence containing any entity alias, else falls back to `sentences[0]`.

### 5.2 Algorithmic Limitations
- **Code-switched hypothesis mismatch:** `entity.canonical_name` is English (e.g., `"Reserve Bank of India"`, `"Salaried Taxpayers"`, `"Farmers"`), producing mixed English-Hindi hypotheses against Hindi premises.
- **Full-document NLI without entity-centric context:** Passing the entire article (truncated at 512 tokens) causes cross-entity sentiment leakage when an article is positive for Entity A and negative for Entity B.
- **Uncalibrated confidence & single-label constraint:** NLI probabilities are treated as direct calibrated reliability weights in `signed_impact(label, confidence)` without temperature scaling or margin uncertainty, and `ImpactLabel.mixed` is never produced at the single-source level.

---

## 6. Sacred Consensus, Source Trust & Drift ([`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py))

### 6.1 Mathematical Formulation

Let an `(event_id, entity_id)` tuple have $M$ source claims $\{(o_i, y_i, c_i)\}_{i=1}^M$, where $o_i$ is the outlet, $y_i \in \{\text{positive}, \text{negative}, \text{neutral}\}$, and $c_i \in [0, 1]$ is the NLI confidence.

1. **Signed Impact Score** ([L48-L56](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L48-L56)):
   $$s(y_i, c_i) = \begin{cases} +\text{clip}(c_i, 0, 1) & y_i = \text{positive} \\ -\text{clip}(c_i, 0, 1) & y_i = \text{negative} \\ 0 & y_i = \text{neutral} \end{cases}$$

2. **Trust Weight Gating** ([L295-L296](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L295-L296)):
   Given current trust $t_{o_i} \in [0, 1]$ (initialized at `DEFAULT_TRUST = 0.50`), the effective weight is:
   $$w_i = \begin{cases} 0 & \text{if } t_{o_i} < \tau_{\text{block}} = 0.40 \\ t_{o_i} & \text{otherwise} \end{cases}$$
   If $\sum_{i=1}^M w_i = 0$, weights fall back to uniform $w_i = 1.0$.

3. **Disagreement Score** ([L59-L78](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L59-L78)):
   Let $\mathcal{A} = \{y_i : w_i > 0\}$ (or all $y_i$ if $\sum w_i = 0$). If $|\mathcal{A}| \le 1$, $D = 0$. Otherwise, with empirical unweighted class proportions $p_k = \frac{|\{y \in \mathcal{A} : y = k\}|}{|\mathcal{A}|}$:
   $$D = \min\left(1.0, \; \frac{-\sum_{k \in \{\text{pos, neg, neu}\}} p_k \log_2 p_k}{\log_2 3}\right)$$

4. **Sacred Consensus Score & Label** ([L110-L156](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L110-L156)):
   $$S_{\text{sacred}} = \frac{\sum_{i=1}^M w_i \cdot s(y_i, c_i)}{\sum_{i=1}^M w_i}$$
   $$\hat{y}_{\text{sacred}} = \begin{cases} \text{mixed} & \text{if } D \ge \tau_{\text{mixed}} = 0.65 \text{ and } |\text{set}(\mathcal{A})| \ge 2 \\ \arg\max_{k} \sum_{i : y_i = k} w_i & \text{otherwise (ties broken by } \frac{\sum_{i: y_i=k} w_i c_i}{\sum_{i: y_i=k} w_i} \text{)} \end{cases}$$

5. **Branch Deviation & Outlier Flag** ([L159-L170](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L159-L170)):
   $$\delta_i = \min\big(2.0, \; |s(y_i, c_i) - S_{\text{sacred}}|\big), \qquad \text{is\_outlier}_i = \mathbb{I}(N_{\text{outlets}} \ge 2 \land \delta_i \ge 0.85)$$

6. **Source Trust EMA Update & Governance Status** ([L173-L191](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L173-L191)):
   Only when $N_{\text{outlets}} \ge 2$:
   $$a_i = \text{clip}(1.0 - \delta_i, \; 0.0, \; 1.0), \qquad t_{o_i}^{(t+1)} = \text{clip}\big((1 - \alpha) t_{o_i}^{(t)} + \alpha \, a_i, \; 0.0, \; 1.0\big), \quad \alpha = 0.15$$
   Governance status: `authenticated` ($t \ge 0.65$), `watchlist` ($0.40 \le t < 0.65$), `blocked` ($t < 0.40$).

7. **Narrative Drift & Situation Criticality Index** ([L194-L232](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L194-L232)):
   - Drift: $\Delta I_t = S_{\text{sacred}, t} - S_{\text{sacred}, t-1}$ (first difference of last two points).
   - Criticality: $\text{SCI} = 0.35\,\text{neg} + 0.25\,\max(0, -\Delta I_t) + 0.20\,\text{spillover} + 0.20\,D$, labeled `ESCALATING` ($\text{SCI} \ge 0.65$), `CONTESTED` ($D \ge 0.65$), `IMPROVING` ($\Delta I_t \ge 0.15$), else `STABLE`.

### 6.2 Core Algorithmic Limitations
1. **No correlation or syndication discounting:** Every article in `(event, entity)` gets weight $t_{o_i}$ independently. Duplicate wire stories or coordinated outlets sum linearly and dominate `S_sacred`, `D`, and `trust_state`.
2. **Unweighted, discrete-only disagreement $D$:** $D$ ignores source trust weights (above $0.40$), NLI confidences, and label polarity distance (e.g., `positive` vs `negative` gets the same entropy as `positive` vs `neutral`).
3. **Label–Score Mismatch:** $\hat{y}_{\text{sacred}}$ sums weights without confidences, while $S_{\text{sacred}}$ multiplies by confidences, allowing $\hat{y}_{\text{sacred}}$ and $\text{sign}(S_{\text{sacred}})$ to contradict each other.
4. **Penalization on genuinely contested events:** On high-$D$ / `"mixed"` events, `update_source_trust` still penalizes every outlet for $\delta_i = |s_i - S_{\text{sacred}}|$, eroding trust of legitimate outlets during real controversy.
5. **No cold-start uncertainty / claim-count calibration:** A new outlet ($n=0$) receives $w=0.50$, letting 2–3 new/Sybil outlets outweigh an established `authenticated` outlet ($w=0.85$).
6. **Event-count EMA instead of continuous-time decay & change-point detection:** Despite the docstring claiming "Time-decayed EMA", $\Delta t$ is unused. Sudden corruption takes ~5 opposite events to fall from `0.90` to `< 0.40`, and recovery is blocked at ingestion.
7. **Single-pass non-iterative estimation within an event:** Unlike iterative truth discovery (TruthFinder, CRH, Dawid-Skene), `S_sacred` uses *prior* trust and does not re-estimate event truth or account for source confusion/bias profiles (e.g., systematically sensationalist vs systematically inverted).
8. **Multi-entity amplification bias:** Processing chronologically by `(timestamp, event_id, entity_id)` gives an outlet reporting on a 5-entity event 5 consecutive EMA updates for a single article.
