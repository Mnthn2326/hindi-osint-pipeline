# Event-Level Source Trust Update Specification

**Target Module:** [`consensus/aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/aggregate.py)  
**Test Suite:** [`consensus/test_aggregate.py`](file:///d:/Projects/ERI/OSINT/consensus/test_aggregate.py)

---

## 1. Problem Statement (Before)

In the previous implementation of `process_batch()` in `consensus/aggregate.py`, rows were sorted by `(event_timestamp, event_id, entity_id)` and source trust was updated **immediately after each individual `(event_id, entity_id)` pair**:

1. **Multiple EMA updates per event:** An outlet reporting on an event with $K$ entities received $K$ sequential EMA contractions $(1 - \alpha)^K$ for a single article/event, giving $K$-entity events $K\times$ the trust leverage of $1$-entity events.
2. **Entity-order dependence:** Because EMA is non-commutative across sequential updates ($(1 - \alpha)((1 - \alpha)t_0 + \alpha a_1) + \alpha a_2 \ne (1 - \alpha)((1 - \alpha)t_0 + \alpha a_2) + \alpha a_1$ whenever $a_1 \ne a_2$), the final trust score depended on arbitrary `entity_id` ordering.
3. **Mid-event weight mutation:** Scoring entity $1$ mutated `trust_state[outlet]["trust"]` before entity $2$ of the *same* event was evaluated—even allowing an outlet to cross below `TRUST_BLOCK_THRESHOLD` (`0.40`) mid-event and receive `weight = 0.0` on subsequent entities within the same event.
4. **Join fan-out & timestamp mismatch:** `process_batch()` outer-joined `EventEntityImpact` to `RawPost` on non-unique `source_id` without deduplication and fell back to `datetime.min` instead of `Event.created_at` when `RawPost.published_at` was `None`.

---

## 2. Event-Level Trust Update Lifecycle (After)

The aggregation pipeline is now decomposed into pure, deterministic functions:
- `compute_alignment(deviation)`
- `aggregate_event_consensus(event_id, entity_claims, trust_state, alpha=EMA_ALPHA)`
- `aggregate_events_chronologically(events_claims, event_timestamps, trust_state=None, alpha=EMA_ALPHA)`
- `process_batch()` (DB loading, deduplication, timestamp resolution, and persistence)

### 2.1 Chronological Event Processing

Events are ordered strictly by `(event_timestamp, event_id)` where `event_timestamp` is resolved as:
$$\tau_e = \min_{(imp, \text{pub}, \text{created}) \in e} (\text{published\_at} \lor \text{Event.created\_at})$$
with `datetime.min` fallback only if both are `None`. Event $e_1$ completes all entity scoring and its single event-level trust update before event $e_2$ begins.

### 2.2 Frozen Pre-Event Snapshot

At the start of event $e$:
1. Every unseen outlet appearing in any entity of event $e$ is initialized with `DEFAULT_TRUST = 0.50`, `claims = 0`, `drifts = 0` (`watchlist`).
2. A **frozen weight map** $w_o^{\text{pre}}$ is snapshot for all outlets in $e$:
   $$w_o^{\text{pre}} = \begin{cases} 0.0 & \text{if } t_o^{\text{pre}} < \tau_{\text{block}} = 0.40 \\ t_o^{\text{pre}} & \text{otherwise} \end{cases}$$
3. Every entity $k \in \mathcal{E}_e$ in event $e$ computes `(consensus_label, sacred_score, disagreement)` via `compute_sacred_consensus` using $w_o^{\text{pre}}$. No trust mutation occurs during entity evaluation.

### 2.3 Entity-Level Observation Aggregation & Single EMA Update

For each corroborated entity $k \in \mathcal{E}_e$ (where `distinct_outlets >= 2`):
- Each observation $(o, y, c)$ computes its deviation $\delta_{e,k,o} = \min(2.0, |s(y, c) - S_{\text{sacred}, e, k}|)$ and bounded alignment:
  $$a_{e,k,o} = \text{clip}(1.0 - \delta_{e,k,o},\; 0.0,\; 1.0)$$
- Counters `claims` and `drifts` (when `is_outlier_branch(dev, distinct_outlets)`) are incremented per claim (pure commutative counters, maintaining $0 \le \text{drift\_incidents} \le \text{total\_claims}$).
- If outlet $o$ has multiple observations for the same entity $k$ in event $e$ (e.g., multiple URLs from the same domain), they are averaged first using `math.fsum` to yield a single per-entity alignment $\bar{a}_{e,k,o}$.

After all entities in event $e$ are evaluated, each corroborated outlet $o$ aggregates across its covered entities $\mathcal{E}_{e,o}^{\text{corr}}$:
$$\bar{a}_{e,o} = \frac{1}{|\mathcal{E}_{e,o}^{\text{corr}}|} \sum_{k \in \mathcal{E}_{e,o}^{\text{corr}}} \bar{a}_{e,k,o}, \qquad \delta_{e,o}^{\text{eff}} = 1.0 - \bar{a}_{e,o}$$
and executes **exactly one** EMA update for event $e$:
$$t_o^{\text{post}} = \text{update\_source\_trust}(t_o^{\text{pre}}, \delta_{e,o}^{\text{eff}}, \alpha) = \text{clip}\big((1 - \alpha)\, t_o^{\text{pre}} + \alpha\, \bar{a}_{e,o},\; 0.0,\; 1.0\big)$$

---

## 3. Design Properties & Preserved Contracts

1. **Exact Entity-Order Invariance:** Because `frozen_weights` are immutable during event $e$ and entity alignments are combined symmetrically via `math.fsum` over sorted entity IDs, any permutation of `entity_id`s produces identical consensus outputs and identical final `trust_score`, `claims`, `drifts`, and `status`.
2. **Single-Entity Backward Compatibility:** When $|\mathcal{E}_{e,o}^{\text{corr}}| = 1$, $\delta_{e,o}^{\text{eff}} = 1.0 - \text{clip}(1.0 - \delta, 0, 1)$, so `update_source_trust(t, delta_eff)` is mathematically identical to `update_source_trust(t, delta)`.
3. **Bounded Per-Entity Alignment Averaging:** Averaging bounded per-entity alignments $a_{e,k,o} \in [0, 1]$ rather than raw deviations $\delta_{e,k,o} \in [0, 2]$ ensures partial agreement ($a_1 = 1.0, a_2 = 0.0 \implies \bar{a} = 0.5$) is distinguished from total disagreement ($a_1 = 0.0, a_2 = 0.0 \implies \bar{a} = 0.0$), while remaining identical to averaging deviations whenever $\delta_{e,k,o} \le 1.0$.
4. **Preserved Constants & Thresholds:** `DEFAULT_TRUST = 0.50`, `EMA_ALPHA = 0.15`, `TRUST_AUTH_THRESHOLD = 0.65`, `TRUST_BLOCK_THRESHOLD = 0.40`, `BRANCH_DEVIATION_THRESHOLD = 0.85`, and `MIXED_DISAGREEMENT_THRESHOLD = 0.65` are all preserved unchanged.
5. **Cold-Start Protection:** Unseen outlets initialize at `0.50` (`watchlist`); uncorroborated single-outlet claims increment `claims` without altering `trust_score`.
6. **Batch Safeguards:** `process_batch()` deduplicates `(event_id, entity_id, source_id)` rows to prevent `RawPost.source_id` outer-join multiplication and closes the DB session in `try/finally` across the full query lifecycle.
