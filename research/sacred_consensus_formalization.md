# Sacred Consensus: Mathematical Formalization, Critical Analysis, and Proposed Reformulation

**Scope:** Rigorous mathematical formalization of the implemented Sacred Consensus framework in [`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py), [`ingestion/common.py`](file:///d:/Projects/ERI/OSINT/ingestion/common.py), [`impact/classify.py`](file:///d:/Projects/ERI/OSINT/impact/classify.py), and [`db/models.py`](file:///d:/Projects/ERI/OSINT/db/models.py), followed by theoretical critique (circularity, minority-truth dynamics, inconsistencies), literature attribution, and a proposed candidate algorithm for review prior to any code modification.

> **Status:** Mathematical specification only. Production code has **not** been modified pending design review.

---

## 0. Global Notation & Implemented Hyperparameters

Let $\mathcal{E} = \{e_1, e_2, \dots, e_T\}$ denote a chronologically ordered stream of clustered news events with timestamps $\tau_{e_1} \le \tau_{e_2} \le \dots \le \tau_{e_T}$, where $\mathcal{K}_e \subseteq \mathcal{K}$ is the set of resolved canonical entities mentioned in event $e$, and $\mathcal{O}$ is the universe of canonicalized publisher/outlet identities.

| Symbol | Code Identifier | Value / Domain | Source |
|---|---|---|---|
| $t_o$ | `SourceProfile.trust_score` | $[0, 1]$, init `DEFAULT_TRUST = 0.50` | [`aggregate.py#L45`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L45) |
| $\alpha$ | `EMA_ALPHA` | $0.15$ | [`aggregate.py#L46`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L46) |
| $\tau_{\text{auth}}$ | `TRUST_AUTH_THRESHOLD` | $0.65$ | [`aggregate.py#L47`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L47) |
| $\tau_{\text{block}}$ | `TRUST_BLOCK_THRESHOLD` | $0.40$ | [`aggregate.py#L48`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L48) |
| $\tau_{\text{branch}}$ | `BRANCH_DEVIATION_THRESHOLD` | $0.85$ | [`aggregate.py#L49`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L49) |
| $\tau_{\text{mixed}}$ | `MIXED_DISAGREEMENT_THRESHOLD` | $0.65$ | [`aggregate.py#L50`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L50) |
| $C$ | `MAX_CLASSES` | $3$ (`positive`, `negative`, `neutral`) | [`aggregate.py#L41`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py#L41) |

---

## 1. Formalization of the Ten Pipeline Components

### 1.1 Source Observations

#### Variables & Domains
For event $e \in \mathcal{E}$ and entity $k \in \mathcal{K}_e$, raw NLP ingestion yields a multiset of article-level observations:
$$X_{e,k} = \big\{(u_r, o_r, y_r, c_r, x_r, \tau_r)\big\}_{r=1}^{R_{e,k}}$$
where $u_r$ is the unique article/post identity (`post_id` or `source_id`), $o_r = \phi_{\text{out}}(u_r, \text{outlet}_r) \in \mathcal{O}$ is the normalized canonical outlet (`normalize_outlet_identity`), $y_r \in \mathcal{Y}_3 = \{\text{pos}, \text{neg}, \text{neu}\}$ is the predicted NLI label, $c_r \in [0, 1]$ is top-1 NLI confidence (default $0.5$ if null), $x_r$ is cleaned article text, and $\tau_r$ is publication or event timestamp.

**Intra-outlet collapse (`collapse_outlet_claims`, L280–L316):** Grouping $X_{e,k}$ by canonical outlet $o \in \mathcal{O}_{e,k}$ maps multi-article sets $X_{e,k,o}$ to one observation $(o, y_{e,k,o}, c_{e,k,o}, x_{e,k,o})$:
$$y_{e,k,o} = \arg\max_{y \in \mathcal{Y}_3} |\{r \in X_{e,k,o} : y_r = y\}| \quad \text{(ties broken by } \arg\max_{y} \bar{c}_{y}\text{)}$$
$$c_{e,k,o} = \frac{1}{|\{r \in X_{e,k,o} : y_r = y_{e,k,o}\}|} \sum_{r : y_r = y_{e,k,o}} c_r$$

**Cross-outlet syndication discounting (`compute_syndication_factors`, L319–L352):** Non-empty texts $\{x_{e,k,o} : x_{e,k,o} \ne \emptyset\}$ are partitioned into syndication clusters $\{\mathcal{G}_1, \dots, \mathcal{G}_G\}$ via `cluster_syndicated_articles(..., body_guard=True)`. Each outlet $o \in \mathcal{G}_g$ receives syndication discount factor and independent source count:
$$\gamma_{e,k,o} = \begin{cases} 1 / |\mathcal{G}_g| & \text{if } o \in \mathcal{G}_g \\ 1.0 & \text{if } x_{e,k,o} = \emptyset \end{cases}, \qquad M_{e,k}^{\text{ind}} = G + |\{o : x_{e,k,o} = \emptyset\}|$$

#### Assumptions
- Canonical outlet normalization correctly identifies publisher ownership without aliasing unrelated outlets.
- Conditional independence holds *across* distinct syndication clusters $\mathcal{G}_g \ne \mathcal{G}_{g'}$.
- NLI labels $(y_r, c_r)$ accurately reflect the outlet's stance toward entity $k$.

#### Intuition
One outlet republishing across mobile/regional URLs should only vote once (`collapse_outlet_claims`), and $m$ wire-copy outlets sharing text within syndication tolerance contribute total weight $\sum_{o \in \mathcal{G}_g} t_o / m$ rather than inflating weight by $m$.

#### Edge Cases & Mathematical Inconsistencies
1. **Conflicting multi-article intra-outlet loss:** If one outlet publishes two articles on `(e, k)` with opposing NLI predictions `("pos", 0.8)` and `("neg", 0.7)`, tie-breaking picks `"pos"` and completely erases the negative report rather than retaining uncertainty or predicting `"mixed"`.
2. **Event-wide vs. entity-window syndication:** `cluster_syndicated_articles` compares full `cleaned_text`. Two syndicated articles sharing 90% wire lead while differing in an entity-specific tail sentence are treated as one cluster; conversely, two outlets publishing non-identical paraphrases of the *same* biased source receive $\gamma = 1.0$ each (no behavioral correlation estimation).
3. **Asymmetric trust-vs-syndication attribution during trust updates:** While voting weights are scaled by $\gamma_{e,k,o}$, every outlet inside a non-singleton syndication cluster still receives a *full un-attenuated EMA trust update* whenever $M_{e,k}^{\text{ind}} \ge 2$ (`aggregate.py#L434-L456`). Thus syndication reduces vote inflation in consensus, yet $m$ syndicators still amplify their joint trust drift rate identically.

---

### 1.2 Entity-Level Impact Representation

#### Variables & Equations
Current discrete-confidence representation (`signed_impact`, L53–L61):
$$s(y, c) = \begin{cases} +\text{clip}(c, 0, 1) & y = \text{positive} \\ -\text{clip}(c, 0, 1) & y = \text{negative} \\ 0 & y \in \{\text{neutral}, \text{mixed}\} \end{cases}$$

*(Note: `impact/classify.py#L75-L78` computes $I_{\text{NLI}} = P(\text{pos}) - P(\text{neg})$ into `sentiment_score`, but `aggregate.py` ignores `sentiment_score` and recomputes $s(y, c)$ from `(label, confidence)`.)*

#### Assumptions
- Scalar magnitude $c$ encodes impact intensity (or strength of polarity) uniformly across positive/negative classes.
- Neutrality has exact scalar equivalence to $0.0$ signed impact regardless of confidence.

#### Intuition
Projects categorical `(label, confidence)` pairs onto a 1-D signed continuum $[-1, +1]$ centered at neutral (`0.0`), allowing weighted arithmetic averaging and Euclidean/L1 distance computation between sources.

#### Edge Cases & Mathematical Inconsistencies
1. **Boundary jump discontinuity:** Over the NLI probability simplex $\Delta^2 = \{(p_+, p_-, p_0)\}$, consider a slight shift from $(0.40, 0.21, 0.39)$ to $(0.39, 0.21, 0.40)$. The continuous sentiment $p_+ - p_-$ changes smoothly from $+0.19$ to $+0.18$, whereas $s(y, c)$ **jumps discontinuously from $+0.40$ to $0.00$**!
2. **Collapse of genuine `mixed` and uncertain `neutral` onto $0.0$:** Both `(pos=0.34, neg=0.33, neu=0.33)` (maximal uncertainty), `(neutral, c=0.99)` (clear non-impact), and `"mixed"` (strong simultaneous positive & negative impact) all map to $s = 0.0$. Consequently, a `mixed` or conflicted report is mathematically indistinguishable from an uninformative neutral report in deviation calculations!
3. **Scalar confounding of stance and NLI uncertainty:** Uncalibrated softmax confidence $c$ conflates *how intensely positive* the event is with *how sure the NLI model is*.

---

### 1.3 Source Reliability

#### Variables & Equations
Each outlet $o \in \mathcal{O}$ maintains state tuple $\theta_o = (t_o, N_o^{\text{cl}}, N_o^{\text{dr}})$ initialized upon first observation (`_ensure_trust_entry`, L270–L277):
$$t_o^{(0)} = \tau_{\text{init}} = 0.50, \qquad N_o^{\text{cl}, (0)} = 0, \qquad N_o^{\text{dr}, (0)} = 0$$
Governance classification (`classify_source_status`, L232–L238):
$$\text{status}(t_o) = \begin{cases} \text{authenticated} & t_o \ge 0.65 \\ \text{watchlist} & 0.40 \le t_o < 0.65 \\ \text{blocked} & t_o < 0.40 \end{cases}$$

#### Assumptions
- Source credibility is adequately represented by a 1-D scalar $t_o \in [0, 1]$ invariant across topics/entity types and symmetric across error types (random noise vs. systematic polarity flip).

#### Intuition
Starts unseen outlets neutrally at `0.50` (`watchlist`), rewards corroborated consensus alignment upward toward `1.0`, and isolates persistently diverging sources below `0.40`.

#### Edge Cases & Mathematical Inconsistencies
1. **Cold-start epistemic blindness (Sybil susceptibility):** $\theta_o = (0.50, 0, 0)$ receives identical voting weight $w_o = 0.50$ to an established outlet $\theta_{o'} = (0.50, 100, 12)$. An adversary registering $3$ fresh domains gets $3 \times 0.50 = 1.50$ weight, immediately overriding one long-standing `authenticated` outlet ($t = 0.90$). In probabilistic terms, there is no sample-size shrinkage or lower confidence bound (e.g., $\text{Beta}(a, b)$ uncertainty interval, CATD $\chi^2$ weighting).
2. **Inability to distinguish noise vs. adversarial inversion:** Under Dawid–Skene, a consistently inverted outlet ($p(\hat{y}=\text{neg} \mid y^*=\text{pos}) \approx 0.9$) actually carries high mutual information ($1$ bit of inverted signal), whereas Sacred Consensus assigns $t_o \to 0$ (blocking it) and treats noisy vs. inverted behavior identically.

---

### 1.4 Confidence-Weighted & Trust-Weighted Aggregation

#### Variables & Equations
At the start of event $e$, weights are snapshot and frozen across all entities $k \in \mathcal{K}_e$ (`aggregate_event_consensus`, L389–L393):
$$w_{e,o}^{\text{pre}} = \begin{cases} 0 & \text{if } t_o^{\text{pre}} < \tau_{\text{block}} \\ t_o^{\text{pre}} & \text{otherwise} \end{cases}$$
With fallback when all reporting outlets are blocked ($\sum_{o \in \mathcal{O}_{e,k}} w_{e,o}^{\text{pre}} = 0$): override $w_{e,o}^{\text{pre}} \leftarrow 1.0$ for all $o \in \mathcal{O}_{e,k}$ (`L170-L171`). Effective weight per outlet-entity claim:
$$w_{e,k,o}^{\text{eff}} = w_{e,o}^{\text{pre}} \cdot \gamma_{e,k,o}$$
Continuous Sacred Score (`L194-L198`):
$$S_{e,k} = \frac{\sum_{o \in \mathcal{O}_{e,k}} w_{e,k,o}^{\text{eff}} \cdot s(y_{e,k,o}, c_{e,k,o})}{\sum_{o \in \mathcal{O}_{e,k}} w_{e,k,o}^{\text{eff}}} \in [-1, +1]$$

#### Intuition
Combines source reliability ($t_o$), syndication independence ($\gamma_{e,k,o}$), and NLI assertion strength ($c_{e,k,o}$) into a normalized weighted centroid on $[-1, +1]$.

#### Edge Cases & Mathematical Inconsistencies
1. **Blocked-source resurrection fallback:** If an event is covered *only* by blocked outlets ($\sum w^{\text{pre}} = 0$), line 170–171 silently resets all their weights to $1.0$, allowing quarantined adversaries to define Sacred Consensus with full unit weight rather than flagging `"unverified"` or abstaining!
2. **Linear weight vulnerability:** Linear weights $w = t$ satisfy only bounded down-weighting: for $t_{\text{bad}} = 0.41$ and $t_{\text{auth}} = 0.90$, only $\lceil 0.90 / 0.41 \rceil = 3$ barely-above-block sources outvote one authenticated source. Under optimal log-odds weighting ($w_o \propto \log \frac{t_o}{1 - t_o}$, or convex $t_o^\gamma$ with $\gamma > 1$), a borderline $0.41$ source carries negative/near-zero log-odds weight.

---

### 1.5 Adaptive Trust Updates

#### Variables & Equations
Let $\mathcal{E}_{e,o}^{\text{corr}} = \{k \in \mathcal{K}_e : o \in \mathcal{O}_{e,k} \land M_{e,k}^{\text{ind}} \ge 2\}$ be the corroborated entities reported by outlet $o$ in event $e$.
- Claim branch deviation (`compute_branch_deviation`, L218–L220):
  $$\delta_{e,k,o} = \min\big(2.0,\; |s(y_{e,k,o}, c_{e,k,o}) - S_{e,k}|\big) \in [0, 2]$$
- Bounded claim alignment (`compute_alignment`, L241–L244):
  $$a_{e,k,o} = \text{clip}(1.0 - \delta_{e,k,o},\; 0.0,\; 1.0) \in [0, 1]$$
- Event-level outlet alignment across entities (`L444–L456`):
  $$\bar{a}_{e,o} = \frac{1}{|\mathcal{E}_{e,o}^{\text{corr}}|} \sum_{k \in \mathcal{E}_{e,o}^{\text{corr}}} \bar{a}_{e,k,o}, \qquad \delta_{e,o}^{\text{eff}} = 1.0 - \bar{a}_{e,o}$$
- Event-level EMA trust update (`update_source_trust`, L247–L255):
  $$t_o^{\text{post}} = \text{clip}\big((1 - \alpha)\, t_o^{\text{pre}} + \alpha \, \bar{a}_{e,o},\; 0.0,\; 1.0\big)$$

If $\mathcal{E}_{e,o}^{\text{corr}} = \emptyset$ (uncorroborated single-cluster event), `claims` increments without updating $t_o$.

#### Assumptions
- Consensus $S_{e,k}$ approximates latent ground truth well enough to serve as a self-supervised target for source calibration.
- All corroborated entities in an event merit equal importance $1 / |\mathcal{E}_{e,o}^{\text{corr}}|$ in evaluating outlet reliability for that event.

#### Intuition
Freezes $w^{\text{pre}}$ before scoring event $e$ and combines all entities of event $e$ into a single EMA step, eliminating order dependence and $K\times$ amplification biases on multi-entity articles.

#### Edge Cases & Mathematical Inconsistencies
1. **Hard truncation at $\delta \ge 1.0$ (`alignment = 0.0`):** Extreme opposite reporting ($\delta = 2.0$, e.g., $s=+1.0$ when $S=-1.0$) produces identical alignment $a = 0.0$ to moderate opposition ($\delta = 1.0$, e.g., $s=0$ when $S=+1.0$ or $s=+0.2$ when $S=-0.8$). The EMA penalizes honest neutral caution identically to high-confidence fabrication!
2. **Contested-event penalty bug:** Even when `disagreement >= 0.65` (`consensus_label == "mixed"`), `update_source_trust` applies full $\alpha = 0.15$ penalty! Consider an evenly split event ($50\%$ pos at $+0.9$, $50\%$ neg at $-0.9$, $S = 0.0$): every participating source suffers $\delta = 0.9 \implies a = 0.1 \implies$ trust shrinks toward $0.1$ on both sides even though the event was legitimately two-sided.
3. **Asymmetric EMA speed away from equilibrium:** $\Delta t_o = \alpha (\bar{a}_{e,o} - t_o)$. Near $t_o = 0.90$, alignment ($a=1$) moves trust by $+0.015$, whereas $a=0$ drops trust by $-0.135$ ($9\times$ steeper); near $t_o = 0.10$, alignment ($a=1$) increases trust by $+0.135$ ($9\times$ steeper than drop). While steep drop at high trust helps detect sudden betrayal, steep single-step jump near $0.35 \to 0.4475$ makes quarantine fragile unless hysteresis is added.

---

### 1.6 Consensus Computation

#### Variables & Equations
Let active non-blocked, positive-syndication claims be $\mathcal{A}_{e,k} = \{y_{e,k,o} : w_{e,k,o}^{\text{eff}} > 0\}$ (with fallback to all claims if empty). Discrete consensus label (`L200–L215`):
$$\hat{y}_{e,k} = \begin{cases} \text{mixed} & \text{if } D_{e,k} \ge \tau_{\text{mixed}} \land |\text{set}(\mathcal{A}_{e,k})| \ge 2 \\ \arg\max_{y \in \mathcal{Y}_3} V_{e,k}(y) & \text{otherwise} \end{cases}$$
where $V_{e,k}(y) = \sum_{o : y_{e,k,o} = y} w_{e,k,o}^{\text{eff}}$, and exact ties in $\arg\max V_{e,k}(y)$ are broken by maximizing average confidence $\frac{\sum_{o : y_o = y} w_{e,k,o}^{\text{eff}} c_{e,k,o}}{V_{e,k}(y)}$.

#### Edge Cases & Mathematical Inconsistencies
**Theorem 1 (Label–Score Sign Contradiction):** *There exist valid inputs $(y, c, w)$ where `compute_sacred_consensus` returns consensus label $\hat{y}_{e,k} = \text{positive}$ while returning strictly negative signed score $S_{e,k} < 0$ (and symmetrically $\hat{y}_{e,k} = \text{negative}$ with $S_{e,k} > 0$).*

**Proof by Counterexample:** Let $M = 3$ with equal trust weights $w_1 = w_2 = w_3 = 0.8$ and $\gamma_i = 1.0$:
- Outlet 1: $(\text{pos}, 0.35)$, Outlet 2: $(\text{pos}, 0.35)$, Outlet 3: $(\text{neg}, 0.95)$.
- Empirical distribution over $\{\text{pos, neg}\}$ is $(2/3, 1/3)$, giving normalized entropy:
  $$D = \frac{-( \frac{2}{3}\log_2 \frac{2}{3} + \frac{1}{3}\log_2 \frac{1}{3} )}{\log_2 3} = \frac{0.9183}{1.5850} = 0.5794 < 0.65 = \tau_{\text{mixed}}.$$
- Because $D < \tau_{\text{mixed}}$, `compute_sacred_consensus` proceeds to vote summation: $V(\text{pos}) = 1.6 > V(\text{neg}) = 0.8 \implies \hat{y}_{e,k} = \text{positive}$.
- Yet the Sacred Score is:
  $$S_{e,k} = \frac{0.8(0.35) + 0.8(0.35) + 0.8(-0.95)}{2.4} = \frac{-0.25}{3} \approx -0.0833 < 0. \qquad \square$$

**Root Cause:** Discrete class voting sums $w^{\text{eff}}$ *without* NLI confidence $c$, whereas $S_{e,k}$ multiplies by $w^{\text{eff}} \cdot c$. This breaks sign consistency between `EventEntityConsensus.consensus_label` and downstream narrative drift / `compute_situation_criticality`.

---

### 1.7 Disagreement Measurement

#### Variables & Equations
Implemented disagreement (`compute_disagreement` / `compute_weighted_disagreement`, L64–L83, L115–L140, L189–L192):
$$D_{e,k} = \begin{cases} 0 & |\mathcal{A}_{e,k}| \le 1 \text{ or } |\text{set}(\mathcal{A}_{e,k})| \le 1 \\ \min\left(1.0,\; \dfrac{-\sum_{y \in \mathcal{Y}_3} \tilde{p}_{e,k}(y) \log_2 \tilde{p}_{e,k}(y)}{\log_2 3}\right) & \text{otherwise} \end{cases}$$
where empirical proportion $\tilde{p}_{e,k}(y)$ weights by syndication factors $\gamma_{e,k,o}$ (if text is present), **excluding blocked outlets ($w_o^{\text{pre}} = 0$) but ignoring trust differences among active outlets ($w_o^{\text{pre}} \ge 0.40$)**.

#### Edge Cases & Mathematical Inconsistencies
1. **Unreachable `mixed` under maximum bipolar polarization (Critical Edge Case!):** Suppose $N$ non-blocked outlets are split cleanly $50\%$ `positive` and $50\%$ `negative` ($0\%$ `neutral`). Binary Shannon entropy is $H = 1.0$ bit; dividing by $\log_2 3 \approx 1.58496$ gives:
   $$D = \frac{1.0}{\log_2 3} \approx 0.6309 < 0.65 = \tau_{\text{mixed}}!$$
   Thus **an exact 50/50 split between positive and negative never reaches `MIXED_DISAGREEMENT_THRESHOLD = 0.65`** and instead picks whichever side had marginally higher average NLI confidence! Yet adding a single minority `neutral` report increases $H / \log_2 3$ past $0.65$ and flips consensus to `"mixed"`.
2. **Ordinal Polarity Blindness:** A 50/50 split of `(positive, negative)` yields the *exact same* $D = 0.6309$ as a benign `(positive, neutral)` split, ignoring that opposing polarities are $2\times$ further apart semantically than positive vs. neutral!
3. **Trust-Blind Variance:** If $t_1 = 0.99$ reports `positive` and two borderline $t_2 = t_3 = 0.401$ outlets report `negative` and `neutral`, unweighted active entropy treats all 3 equally ($D = 1.0 \implies \text{"mixed"}$), even though trusted mass is heavily concentrated ($0.99$ vs $0.802$ split two ways).

---

### 1.8 Quarantine Mechanism

#### Equations
Two coupled gates:
1. **Soft Consensus Mask (`aggregate_event_consensus` L392):** $w_{e,o}^{\text{pre}} = 0$ if $t_o^{\text{pre}} < \tau_{\text{block}} (= 0.40)$.
2. **Hard Ingestion Gate (`ingestion/common.py#L258-L266, L319`):**
   $$\text{post\_status}(o) = \begin{cases} \text{"quarantined"} & \text{if } \text{status}(o) = \text{"blocked"} \iff t_o < 0.40 \\ \text{"pending"} & \text{otherwise} \end{cases}$$

#### Outlier Branch Flag (`is_outlier_branch`, L223–L229)
A claim triggers drift incident increment (`drifts += 1`) iff $M_{e,k}^{\text{ind}} \ge 2$ and $\delta_{e,k,o} \ge \tau_{\text{branch}} (= 0.85)$.

#### Edge Cases & Mathematical Inconsistencies
1. **Absorbing-State / One-Way Trapdoor Bug:** Once `SourceProfile.status` enters `"blocked"` ($t_o < 0.40$), `ingestion/common.py` marks all newly ingested posts `"quarantined"`. Downstream stages (`clean`, `cluster`, `entities`, `impact`) process only `"pending"`/`"cleaned"` posts, generating **zero** `EventEntityImpact` rows for outlet $o$. Consequently, `aggregate_events_chronologically` receives no new observations for $o$, locking $t_o < 0.40$ forever (**non-ergodic absorbing barrier**).
2. **Binary cutoff instability at $0.40$:** No hysteresis margin exists between entering block (`< 0.40`) and exiting block (`>= 0.40`), so an observed outlet oscillating around `0.39 <-> 0.41` repeatedly flips between full zero weight and weight `0.41`.

---

### 1.9 Recovery Mechanism

#### Equations (Theoretical Recurrence vs. System Reality)
In pure EMA iteration ($a_{e,o} = 1.0$ consistently after dropping to $t^{(0)} < 0.40$):
$$t_o^{(n)} = 1 - (1 - \alpha)^n (1 - t_o^{(0)})$$
The exact number of consecutive fully-aligned corroborated events ($a = 1.0$) required to cross target $t^*$ is:
$$n_{\text{recover}}(t^{(0)} \to t^*) = \left\lceil \frac{\ln\!\big((1 - t^*) / (1 - t^{(0)})\big)}{\ln(1 - \alpha)} \right\rceil$$
With $\alpha = 0.15$:
- From $t^{(0)} = 0.35$ to $t^* = 0.40$: $n = \lceil \ln(0.60/0.65)/\ln 0.85 \rceil = 1$ event (`0.4475`).
- From $t^{(0)} = 0.10$ to $t^* = 0.40$: $n = \lceil \ln(0.60/0.90)/\ln 0.85 \rceil = 3$ events (`0.447`).
- From $t^{(0)} = 0.10$ to `authenticated` ($t^* = 0.65$): $n = \lceil \ln(0.35/0.90)/\ln 0.85 \rceil = 6$ events (`0.660`).

Conversely, time-to-detect sudden betrayal from $t^{(0)} = 0.90$ under $a = 0.0$ ($t^{(n)} = (1 - \alpha)^n t^{(0)}$):
$$n_{\text{corrupt}}(0.90 \to 0.40) = \left\lceil \frac{\ln(0.40 / 0.90)}{\ln 0.85} \right\rceil = 5 \text{ events } (t^{(5)} = 0.3993).$$

#### Edge Cases & Mathematical Inconsistencies
1. **Unreachable in production pipeline:** Because `ingestion/common.py` diverts `blocked` posts into `"quarantined"`, $n_{\text{recover}} = \infty$ in production unless an external shadow/probation mechanism feeds `blocked` posts through NLI while keeping consensus weight $w_o = 0$.
2. **Slow response to sudden adversarial betrayal (5-event lag):** A hijacked `authenticated` outlet ($t = 0.90$) continues voting with positive weights $(0.90, 0.765, 0.650, 0.553, 0.470)$ across **five full corroborated malicious events** before hitting $t < 0.40$!
3. **Asymmetric trust-milking vulnerability:** A strategic outlet recovers $0.10 \to 0.45$ in 3 aligned cheap/uncontroversial events, then can disrupt high-stakes events again with zero memory of historical drift incidents (`drift_incidents` is strictly a logging counter and never enters $w_o$ or recovery speed!).

---

### 1.10 Temporal Trust Evolution

#### Equations
Currently, `aggregate_events_chronologically` sorts events by $\tau_e = \min_{r \in e}(\tau_r^{\text{pub}} \lor \tau_e^{\text{created}})$ and executes discrete event-step updates $t_o^{(e)} = (1 - \alpha) t_o^{(e-1)} + \alpha \bar{a}_{e,o}$.

#### Identified Mathematical Inconsistencies
1. **Discrete event-index decay vs. documented continuous-time decay:** Despite the docstring description *"Time-decayed Exponential Moving Average (EMA)"*, inter-event duration $\Delta \tau_{e,o} = \tau_e - \tau_{e-1,o}$ never enters the update! Two articles published $10$ minutes apart decay prior history identically to two articles published $1$ year apart.
2. **Destructive batch rebuild (`process_batch`, L553–L554):** Recomputing trust by wiping `SourceProfile` and scanning all surviving DB rows violates online Markov sufficiency, erases state if older events are pruned/archived, and prevents incremental streaming operation.

---

## 2. Literature Grounding: Established vs. Methodological Contributions

> Never relabel standard equations as novel. Below is an honest attribution across Truth Discovery (TD), crowdsourced aggregation, and online learning.

| Component | Literature Precedent (Established) | Candidate Contribution of Sacred Consensus Reformulation |
|---|---|---|
| **Confidence-weighted linear aggregation** | Direct instance of weighted conflict resolution (CRH, Li et al. 2014; TruthFinder, Yin et al. 2007). | Coupling continuous NLI belief distributions (`pos, neg, neu, mixed`) with syndication-adjusted trust weights. |
| **Shannon entropy disagreement** | Standard multi-class dispersion metric in ensemble/crowdsourcing literature. | **Ordered polarity-aware & trust-weighted dispersion** distinguishing extreme polarization (`pos` vs `neg`) from mild uncertainty (`pos` vs `neu`) and resolving the $D = 0.6309 < 0.65$ bipolar paradox. |
| **EMA trust smoothing** | Standard stochastic approximation / fixed-step exponential forgetting. | **Continuous-time, uncertainty-gated EMA/Beta-CUSUM trust adaptation:** attenuates trust updates during genuine contestation (`1 - D_weighted`) to protect minority truth-tellers, plus change-point adaptive forgetting for sudden source corruption. |
| **Copy / syndication discounting ($1/m$)** | Accu / AccuCopy (Dong et al. 2009) estimates copy networks from shared false-value co-occurrence. | **Text-semantic wire syndication discounting:** directly extracts copying structure from multilingual article text embeddings/MinHash *inside* events, separating textual wire syndication from independent corroboration. |
| **Cold-start Beta shrinkage / LCB** | Bayesian Beta–Bernoulli credibility + CATD $\chi^2$ lower bounds (Li et al. 2015). | Established statistical regularization adapted to prevent Sybil / low-count news domains from outvoting established outlets. |
| **Probation / Shadow Quarantine** | Shadow evaluation / bandit exploration–exploitation & hysteresis control. | **Decoupled observation vs. influence (`w = 0` shadow scoring + hysteresis recovery gate)** enabling finite-time rehabilitation from false quarantine or temporary corruption. |
| **Entity-order & count invariance** | Standard algebraic invariance via frozen pre-step snapshots and symmetric reduction. | Essential systems invariant preventing multi-entity article structure from corrupting outlet credibility dynamics. |

**Central Methodological Thesis:** Unlike classical Truth Discovery—which assumes direct observations of a single unambiguous ground-truth fact—*Sacred Consensus* addresses **multilingual entity-level narrative consensus under imperfect NLI observers**, where (i) textual wire syndication is observable in prose, (ii) genuine contestation (`mixed`) is a valid target class rather than noise, and (iii) minority truthful scoops must not be eroded by majority spin or quarantined permanently without recovery paths.

---

## 3. Theoretical Analysis of Critical Failure Regimes

### 3.1 Circular Feedback Loops Between Consensus and Trust

Across the chronological stream $e = 1, 2, \dots$, Consensus and Source Trust form a coupled discrete-time dynamical system:
$$S_{e,k} = \mathcal{F}\big(\mathbf{s}_{e,k}, \mathbf{t}^{(e-1)}\big), \qquad \mathbf{t}^{(e)} = \mathcal{G}\big(\mathbf{t}^{(e-1)}, \mathbf{s}_{e}, \mathbf{S}_{e}\big).$$

While freezing $\mathbf{t}^{(e-1)}$ inside event $e$ breaks *intra-event* fixed-point circularity, **cross-event positive feedback (Matthew Effect / Echo-Chamber Capture)** arises whenever a correlated bloc $\mathcal{C} \subset \mathcal{O}$ achieves initial weighted voting dominance over truth-telling outlets $\mathcal{T} \subset \mathcal{O}$:

**Proposition 1 (Echo-Chamber Capture):** Suppose on a sequence of events, bloc $\mathcal{C}$ emits identical stance $s_{\mathcal{C}} = +1.0$ while truthful minority $\mathcal{T}$ emits $s_{\mathcal{T}} = -1.0$, with $\sum_{o \in \mathcal{C}} w_o^{\text{pre}} > \sum_{o \in \mathcal{T}} w_o^{\text{pre}}$. Then:
1. $S_{e} > 0$, making $\delta_{e, \mathcal{C}} < 1.0 < \delta_{e, \mathcal{T}}$.
2. Consequently $a_{e, \mathcal{C}} > 0$ while $a_{e, \mathcal{T}} \le 0$ (`0.0` once $S_e \ge 0$), driving $t_{\mathcal{C}}^{(e)} \uparrow$ and $t_{\mathcal{T}}^{(e)} \downarrow$.
3. Within finite steps $n \le \lceil \ln(0.40 / t_{\mathcal{T}}^{(0)}) / \ln(1-\alpha) \rceil$, every $o \in \mathcal{T}$ crosses $t_o < \tau_{\text{block}} = 0.40$, dropping its future consensus weight to $0$. Beyond this point, $S_{e'} \equiv +1.0$ unconditionally—the consensus has been permanently captured even if all outlets in $\mathcal{C}$ fabricate claims.

*Mitigation Requirement:* Breaking echo-chamber capture requires (a) correlation/faction discounting beyond verbatim text copies, (b) conservative cold-start weights (preventing instant bloc spawning), (c) super-linear trust advantages for vetted anchors, and (d) uncertainty-gated trust preservation during disagreement.

---

### 3.2 Truthful Minority vs. Untruthful / Correlated Majority

Consider 1 truthful outlet ($t_1 \in (0, 1]$, score $s_1 = +c_1$) dissenting against $K$ wrong majority outlets ($t_j = t_0$, score $s_j = -c_0$):

1. **Uncorrelated / Non-Syndicated Majority ($K$ distinct non-copy texts):**
   Even if outlet 1 is maximally trusted ($t_1 = 1.0, c_1 = 1.0$), $S_{e,k} \le 0$ whenever $K \cdot t_0 \cdot c_0 \ge 1.0$. For $K = 3$ cold-start outlets ($t_0 = 0.50, c_0 = 0.80$), majority signed mass is $3(0.50)(0.80) = 1.20 > 1.0$. Thus **3 brand-new wrong outlets flip Sacred Consensus against a $t=1.0$ authenticated source**, push $\delta_1 = 1.0 - S > 1.0 \implies a_1 = 0$, increment `drift_incidents` for the truthful outlet, and decrease $t_1$ by $0.15$!
2. **Syndicated Wire Copy Majority ($K$ copies from 1 wire source):**
   With `compute_syndication_factors`, $\gamma_j = 1/K$, collapsing effective majority weight to $t_0 \cdot c_0 \le 0.50 \times 1.0 = 0.50 < t_1 c_1$ (for $t_1 = 0.9, c_1 = 0.85 \implies 0.765$), so **text syndication discounting successfully rescues an authenticated truthful minority from wire-copy majorities**, *unless* majority outlets paraphrase copies past `dedup_threshold`.
3. **Genuine Two-Sided Minority Controversy (`D >= 0.65`):**
   Suppose 1 positive ($+0.8$), 1 negative ($-0.8$), 1 neutral ($0.0$) with equal trust ($0.75$): $D = 1.0 \implies \hat{y} = \text{mixed}$ and $S = 0.0$. Yet current EMA penalizes *all* outlets reporting clear positive or negative impact ($\delta = 0.8 \implies a = 0.2$), pulling their trust down by $0.15 \times (0.2 - 0.75) = -0.0825$ simply for reporting one side of an authentically mixed story!

---

## 4. Proposed Reformulated Sacred Consensus Methodology

To resolve the 10 edge cases and mathematical inconsistencies without abandoning the core domain strengths of Sacred Consensus, we propose **Sacred Consensus v2 (SC-v2)** for review:

### 4.1 Continuous Belief Impact Vector
Replace discontinuous top-1 `signed_impact(y, c)` with full NLI simplex belief $\mathbf{p}_{e,k,o} = (p_+, p_-, p_0, p_{\text{mix}}) \in \Delta^3$ (or $(p_+, p_-, p_0) \in \Delta^2$ under 3-class NLI) and Lipschitz signed stance:
$$s_{e,k,o}^{\text{cont}} = p_+ - p_- \in [-1, +1]$$
eliminating neutral-boundary jump discontinuities.

### 4.2 Cold-Start Bayesian Credibility & Super-Linear Voting Weight
Model each outlet's reliability via an asymmetric time-decayed Beta posterior $(\alpha_o, \beta_o)$ with cold-start prior $(\alpha_0 = 2.0, \beta_0 = 3.0)$ (prior mean $\mu_0 = 0.40$, guarded weight until corroborated evidence arrives):
$$\hat{t}_o = \frac{\alpha_o}{\alpha_o + \beta_o}, \qquad \sigma_o = \sqrt{\frac{\alpha_o \beta_o}{(\alpha_o + \beta_o)^2(\alpha_o + \beta_o + 1)}}$$
Use a conservative **Lower Confidence Bound (LCB)** + convex exponent $\eta \ge 1.5$ (and zero weight when quarantined):
$$t_o^{\text{lcb}} = \max(0, \hat{t}_o - \kappa \sigma_o), \qquad w_o^{\text{pre}} = \mathbb{I}(\text{status}_o \ne \text{blocked}) \cdot (t_o^{\text{lcb}})^\eta$$
*Effect:* Cold-start Sybil accounts ($n=0 \implies \hat{t}=0.40, \sigma \approx 0.20, t^{\text{lcb}} \approx 0.10$) carry minimal voting power $0.10^{1.5} \approx 0.03$ compared to a proven `authenticated` outlet ($t^{\text{lcb}} \approx 0.85 \implies 0.85^{1.5} \approx 0.78$, a $\mathbf{26\times}$ voting ratio instead of $1.7\times$).

### 4.3 Unified Trust-Weighted Belief, Polarity-Aware Disagreement & Consistent Consensus
Compute normalized weighted NLI probability vector and signed score from the *same* effective weights $w_{e,k,o}^{\text{eff}} = w_{e,o}^{\text{pre}} \cdot \gamma_{e,k,o}$:
$$\bar{\mathbf{p}}_{e,k} = \frac{\sum_o w_{e,k,o}^{\text{eff}} \mathbf{p}_{e,k,o}}{\sum_o w_{e,k,o}^{\text{eff}}}, \qquad S_{e,k} = \bar{p}_{+, e, k} - \bar{p}_{-, e, k}$$
Define **polarity-aware weighted disagreement** combining trust-weighted entropy and normalized signed variance (automatically resolving the bipolar $50/50$ $0.6309 < 0.65$ paradox):
$$D_{e,k} = \frac{1}{2}\left[\frac{H(\bar{\mathbf{p}}_{e,k})}{\log_2 |\mathcal{Y}|} + \frac{\sum_o w_{e,k,o}^{\text{eff}} (s_{e,k,o}^{\text{cont}} - S_{e,k})^2}{\sum_o w_{e,k,o}^{\text{eff}}}\right] \in [0, 1]$$
Define **label-consistent consensus**:
$$\hat{y}_{e,k} = \begin{cases} \text{unverified} & \text{if } \sum_o w_{e,k,o}^{\text{eff}} = 0 \text{ (all blocked)} \\ \text{mixed} & \text{if } D_{e,k} \ge \tau_{\text{mixed}} \lor \min(\bar{p}_+, \bar{p}_-) \ge \tau_{\text{bipolar}} \\ \arg\max_{y \in \{\text{pos, neg, neu}\}} \bar{p}_{y, e, k} & \text{otherwise} \end{cases}$$
Now `arg max p_bar` and `p_bar_+ - p_bar_-` share the exact same underlying distribution $\bar{\mathbf{p}}_{e,k}$, eliminating Theorem 1 sign contradictions!

### 4.4 Continuous-Time Decay, Uncertainty-Gated Updates & Change-Point Detection
1. **Continuous-Time Prior Shrinkage:** Before processing event $e$ at time $\tau_e$ ($\Delta \tau = \max(0, \tau_e - \tau_{o,\text{last}})$ in days), exponentially forget stale pseudo-counts toward prior $(\alpha_0, \beta_0)$ with half-life $H$ (e.g., $30$ days, decay $\lambda = 2^{-\Delta \tau / H}$):
   $$(\alpha_o, \beta_o) \leftarrow \big(\alpha_0 + \lambda(\alpha_o - \alpha_0),\; \beta_0 + \lambda(\beta_o - \beta_0)\big)$$
2. **Smooth Contradiction-Free Alignment & Controversy Gating:** Measure smooth alignment without $\delta \ge 1.0$ truncation loss:
   $$a_{e,k,o} = 1 - \frac{1}{2}|s_{e,k,o}^{\text{cont}} - S_{e,k}| \in [0, 1]$$
   Aggregate symmetrically across corroborated entities $\mathcal{E}_{e,o}^{\text{corr}}$, and gate evidence weight by $(1 - D_{e,k})$ and syndication factor $\gamma_{e,k,o}$ so genuinely contested (`mixed`) events and wire duplicates do not over-penalize minority truth-tellers or over-reward syndicators:
   $$\tilde{\nu}_{e,o} = \frac{1}{|\mathcal{E}_{e,o}^{\text{corr}}|} \sum_{k \in \mathcal{E}_{e,o}^{\text{corr}}} (1 - D_{e,k}) \, \gamma_{e,k,o}, \qquad (\alpha_o, \beta_o) \leftarrow (\alpha_o + \tilde{\nu}_{e,o} \bar{a}_{e,o},\; \beta_o + \tilde{\nu}_{e,o}(1 - \bar{a}_{e,o}))$$
3. **CUSUM Sudden Corruption Detector:** Maintain cumulative residual CUSUM statistic $U_o^{(e)} = \max(0,\, U_o^{(e-1)} + (1 - \bar{a}_{e,o}) - \mu_{\text{err}})$. When $U_o^{(e)} \ge h_{\text{cusum}}$ triggers a regime-shift alarm, accelerate forgetting ($\lambda \leftarrow 0.5$) and transition to `"blocked"` within 2–3 severe deviations instead of 5.

### 4.5 Hysteresis Quarantine & Shadow Probation Recovery
Replace the `ingestion/common.py` hard trapdoor with **shadow scoring + hysteresis**:
- Ingestion marks `"blocked"` outlet posts as `"probation"` (still passes through NLP so $\bar{a}_{e,o}$ is measured, while consensus voting weight stays $w_o = 0.0$ — safe zero distortion!).
- **Dual Threshold Hysteresis:** Enter `"blocked"` when $\hat{t}_o < 0.40$ (or CUSUM alarm triggers); remain `"blocked"` in shadow observation until $\hat{t}_o \ge \tau_{\text{recover}} = 0.48$ (`0.08` hysteresis deadband preventing chattering!).

---

## 5. Proposed Sacred Consensus v2 Algorithm Pseudocode

```text
ALGORITHM SacredConsensusV2(Events E, Prior (alpha_0, beta_0), Thresholds):
Input:
  Chronologically ordered events E = [e_1, ..., e_T] with timestamps tau_e
  Params: eta = 1.5, kappa = 1.0, half_life_days = 30.0
          tau_auth = 0.65, tau_block = 0.40, tau_recover = 0.48
          tau_mixed = 0.60, tau_bipolar = 0.35
          cusum_drift = 0.35, cusum_limit = 1.20

Initialize state[o] = (alpha=alpha_0, beta=beta_0, status="watchlist", cusum=0.0, last_ts=None)

FOR event e in sorted(E, key=(tau_e, e.id)):
    // Step 1: Collapse intra-outlet duplicates per entity, normalize outlets
    FOR entity k in sorted(e.entities):
        raw_claims = e.claims[k]
        // Average probability simplex vectors per outlet rather than dropping ties
        O_ek[k] <- collapse_outlet_distributions(raw_claims)
        syn_factors[k], indep_count[k] <- compute_syndication_factors(O_ek[k].texts)

    // Step 2: Continuous-time decay & freeze pre-event voting weights
    W_pre <- {}
    FOR outlet o in sorted(union_outlets(O_ek)):
        Ensure state[o] initialized
        IF state[o].last_ts is not None:
            dt_days <- max(0.0, (tau_e - state[o].last_ts).days)
            decay <- 2 ^ (-dt_days / half_life_days)
            state[o].alpha <- alpha_0 + decay * (state[o].alpha - alpha_0)
            state[o].beta  <- beta_0  + decay * (state[o].beta  - beta_0)

        t_hat <- state[o].alpha / (state[o].alpha + state[o].beta)
        sigma <- sqrt((state[o].alpha * state[o].beta) /
                      ((state[o].alpha + state[o].beta)^2 * (state[o].alpha + state[o].beta + 1)))
        t_lcb <- max(0.0, t_hat - kappa * sigma)

        // Blocked sources stay in shadow mode (weight=0) to enable measurable recovery
        W_pre[o] <- 0.0 IF state[o].status == "blocked" ELSE (t_lcb ^ eta)

    // Step 3: Score every entity symmetrically using frozen W_pre
    outlet_entity_updates <- defaultdict(list)
    FOR entity k in sorted(O_ek.keys()):
        weights_eff <- [W_pre[o] * syn_factors[k][o] FOR o in O_ek[k]]
        IF sum(weights_eff) == 0.0:
            Emit ConsensusResult(e, k, label="unverified", score=0.0, disagreement=0.0)
            CONTINUE

        // Consistent distribution, continuous score, and polarity-aware disagreement
        p_bar <- sum(w * p_o) / sum(weights_eff)
        S_ek <- p_bar["positive"] - p_bar["negative"]
        H_norm <- shannon_entropy(p_bar) / log2(len(p_bar))
        var_norm <- sum(w * ((p_o["pos"] - p_o["neg"]) - S_ek)^2) / sum(weights_eff)
        D_ek <- 0.5 * (H_norm + var_norm)

        IF D_ek >= tau_mixed OR min(p_bar["positive"], p_bar["negative"]) >= tau_bipolar:
            y_hat <- "mixed"
        ELSE:
            y_hat <- argmax_{y in {pos, neg, neu}} p_bar[y]

        Emit ConsensusResult(e, k, label=y_hat, score=S_ek, disagreement=D_ek)

        // Collect corroboration statistics (also computed for blocked shadow outlets)
        IF indep_count[k] >= 2:
            FOR o, p_o, syn_fac in O_ek[k]:
                s_o <- p_o["positive"] - p_o["negative"]
                a_eko <- 1.0 - 0.5 * abs(s_o - S_ek)          // Smooth in [0, 1]
                gate_eko <- (1.0 - D_ek) * syn_fac              // Controversy & copy gating
                outlet_entity_updates[o].append((a_eko, gate_eko))

    // Step 4: Exactly ONE event-level Beta + CUSUM update per corroborated outlet
    FOR outlet o in sorted(outlet_entity_updates.keys()):
        a_event <- mean(a FOR (a, _) in outlet_entity_updates[o])
        nu_event <- mean(g FOR (_, g) in outlet_entity_updates[o])

        state[o].alpha <- state[o].alpha + nu_event * a_event
        state[o].beta  <- state[o].beta  + nu_event * (1.0 - a_event)

        // Sudden corruption CUSUM test
        err <- 1.0 - a_event
        state[o].cusum <- max(0.0, state[o].cusum + (err - cusum_drift))
        IF state[o].cusum >= cusum_limit:
            // Rapid forgetting on detected regime change
            state[o].alpha <- alpha_0 + 0.35 * (state[o].alpha - alpha_0)
            state[o].beta  <- beta_0  + 0.35 * (state[o].beta  - beta_0)
            state[o].status <- "blocked"
            state[o].cusum <- 0.0
        ELSE:
            t_new <- state[o].alpha / (state[o].alpha + state[o].beta)
            IF state[o].status == "blocked":
                IF t_new >= tau_recover:
                    state[o].status <- "watchlist"
            ELSE:
                IF t_new < tau_block:      state[o].status <- "blocked"
                ELSE IF t_new >= tau_auth: state[o].status <- "authenticated"
                ELSE:                      state[o].status <- "watchlist"

        state[o].last_ts <- tau_e

RETURN ConsensusResults, state
```

---

## 6. Summary of Verification Priorities (Next Phase, After Design Review)

Before adopting any SC-v2 reformulation into production:
1. Build an **isolated research simulation & empirical benchmark** comparing Majority Vote, Existing Sacred Consensus (`consensus/aggregate.py`), Dawid–Skene, TruthFinder, CRH, CATD, and SC-v2 across all 7 regimes (syndication, correlation, adversarial spin, truthful minority, cold-start Sybil, sudden betrayal & recovery, and non-stationary temporal drift).
2. Verify whether SC-v2 strictly dominates Existing Sacred Consensus on **False Quarantine Rate (minority truth)**, **Time-to-Detect (betrayal)**, **Time-to-Recover**, **Echo-Chamber Resistance**, and **Consensus Macro-F1 / MAE** under fixed seeds and bootstrap confidence intervals.
