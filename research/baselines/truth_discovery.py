"""Standardized reference implementations of multi-source aggregation algorithms.

All algorithms consume the same standardized observation stream:
Each event item dict has:
  - event_id: int
  - entity_id: int
  - timestamp: Optional[datetime]
  - observations: list of dicts {outlet, label, confidence, text, probs (optional)}

And produce identical `StandardizedPrediction` outputs per (event_id, entity_id):
  - predicted_label: 'positive' | 'negative' | 'neutral' | 'mixed'
  - predicted_score: signed scalar in [-1.0, +1.0]
  - class_probs: normalized dict over ('positive', 'negative', 'neutral', 'mixed')

Baselines implemented faithfully (without artificial weakening):
1. Simple Majority Voting (unweighted plurality over observed labels)
2. Confidence-Weighted Voting (soft confidence mass aggregation)
3. Dawid-Skene (1979) EM estimation of latent labels & per-source confusion matrices
4. TruthFinder (Yin et al., 2007) iterative Bayesian belief & inter-claim implication
5. CRH (Li et al., 2014) optimization minimizing weighted loss with logarithmic weights
6. Sacred Consensus v1 (`consensus.aggregate.aggregate_events_chronologically` unmodified)
7. Sacred Consensus v2 (research formulation: Beta-LCB weights, controversy gating, CUSUM, shadow recovery)
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from consensus.aggregate import (
    aggregate_events_chronologically,
    compute_syndication_factors,
    signed_impact,
)

CLASSES_3 = ("positive", "negative", "neutral")
CLASSES_4 = ("positive", "negative", "neutral", "mixed")


@dataclass(frozen=True)
class StandardizedPrediction:
    event_id: int
    entity_id: int
    predicted_label: str
    predicted_score: float
    class_probs: Dict[str, float]


def _obs_probs(obs: Mapping[str, Any]) -> Dict[str, float]:
    """Build calibrated 3-class simplex distribution from Standardized observation."""
    if obs.get("probs"):
        raw = obs["probs"]
        p = {c: max(0.0, float(raw.get(c, 0.0))) for c in CLASSES_3}
        s = sum(p.values())
        if s > 0:
            return {c: p[c] / s for c in CLASSES_3}

    lbl = str(obs["label"]).lower()
    conf = max(0.0, min(1.0, float(obs.get("confidence", 0.5))))
    rem = (1.0 - conf) / 2.0
    return {c: (conf if c == lbl else rem) for c in CLASSES_3}


def _pad4(probs3: Mapping[str, float], mix_prob: float = 0.0) -> Dict[str, float]:
    mp = max(0.0, min(1.0, mix_prob))
    scale = 1.0 - mp
    s3 = sum(probs3.get(c, 0.0) for c in CLASSES_3) or 1.0
    out = {c: scale * (float(probs3.get(c, 0.0)) / s3) for c in CLASSES_3}
    out["mixed"] = mp
    return out


# ── 1. Simple Majority Voting ──────────────────────────────────────────────
def run_majority_voting(items: Sequence[Mapping[str, Any]]) -> List[StandardizedPrediction]:
    """Unweighted plurality voting over observed source labels."""
    preds: List[StandardizedPrediction] = []
    for it in items:
        obs = it["observations"]
        if not obs:
            preds.append(StandardizedPrediction(it["event_id"], it["entity_id"], "neutral", 0.0, _pad4({"neutral": 1.0})))
            continue
        counts = Counter(str(o["label"]).lower() for o in obs)
        n = len(obs)
        # Break exact count ties deterministically by average confidence
        max_c = max(counts.values())
        cands = [c for c, cnt in counts.items() if cnt == max_c]
        if len(cands) == 1:
            lbl = cands[0]
        else:
            lbl = max(cands, key=lambda c: sum(float(o.get("confidence", 0.5)) for o in obs if str(o["label"]).lower() == c))
        probs3 = {c: counts.get(c, 0) / n for c in CLASSES_3}
        score = sum(signed_impact(o["label"], o.get("confidence", 0.5)) for o in obs) / n
        preds.append(StandardizedPrediction(it["event_id"], it["entity_id"], lbl, score, _pad4(probs3)))
    return preds


# ── 2. Confidence-Weighted Voting ──────────────────────────────────────────
def run_confidence_weighted_voting(items: Sequence[Mapping[str, Any]]) -> List[StandardizedPrediction]:
    """Soft voting weighted directly by source-level NLI confidence."""
    preds: List[StandardizedPrediction] = []
    for it in items:
        obs = it["observations"]
        if not obs:
            preds.append(StandardizedPrediction(it["event_id"], it["entity_id"], "neutral", 0.0, _pad4({"neutral": 1.0})))
            continue
        mass = {c: 0.0 for c in CLASSES_3}
        total_w = 0.0
        signed_sum = 0.0
        for o in obs:
            c = max(1e-4, float(o.get("confidence", 0.5)))
            p = _obs_probs(o)
            for cls in CLASSES_3:
                mass[cls] += c * p[cls]
            total_w += c
            signed_sum += c * (p["positive"] - p["negative"])
        probs3 = {cls: mass[cls] / (sum(mass.values()) or 1.0) for cls in CLASSES_3}
        lbl = max(CLASSES_3, key=lambda cls: probs3[cls])
        preds.append(StandardizedPrediction(it["event_id"], it["entity_id"], lbl, signed_sum / (total_w or 1.0), _pad4(probs3)))
    return preds


# ── 3. Dawid-Skene (1979) EM ───────────────────────────────────────────────
def run_dawid_skene(
    items: Sequence[Mapping[str, Any]],
    max_iter: int = 80,
    tol: float = 1e-6,
    laplace: float = 0.5,
) -> List[StandardizedPrediction]:
    """Full Dawid-Skene (1979) EM algorithm over observed (item, outlet, label) tuples.

    Naturally skips missing observations by factoring likelihoods only over observed
    sources per item, and learns full 3x3 confusion matrices per source (detecting inverted adversaries).
    """
    n_items = len(items)
    if n_items == 0:
        return []

    k_idx = {c: i for i, c in enumerate(CLASSES_3)}
    outlets = sorted({str(o["outlet"]) for it in items for o in it["observations"]})
    # Map item -> list of (outlet, label_idx); collapse multiple same-outlet obs cleanly
    item_obs: List[List[Tuple[str, int]]] = []
    for it in items:
        by_out: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        for o in it["observations"]:
            lbl_s = str(o["label"]).lower()
            li = k_idx.get(lbl_s, k_idx["neutral"])
            by_out[str(o["outlet"])].append((li, float(o.get("confidence", 0.5))))
        pairs: List[Tuple[str, int]] = []
        for out in sorted(by_out.keys()):
            best_li = Counter(x[0] for x in by_out[out]).most_common(1)[0][0]
            pairs.append((out, best_li))
        item_obs.append(pairs)

    # Initialize q_{j, c} via empirical label frequencies
    q = []
    for pairs in item_obs:
        counts = [1e-3, 1e-3, 1e-3]
        for _, li in pairs:
            counts[li] += 1.0
        s = sum(counts)
        q.append([c / s for c in counts])

    for _ in range(max_iter):
        # M-step: class priors & per-source 3x3 confusion matrices
        pi = [sum(q[j][c] for j in range(n_items)) + laplace for c in range(3)]
        pi_sum = sum(pi)
        pi = [x / pi_sum for x in pi]

        conf_mats: Dict[str, List[List[float]]] = {
            out: [[laplace for _ in range(3)] for _ in range(3)] for out in outlets
        }
        for j, pairs in enumerate(item_obs):
            for out, li in pairs:
                for c in range(3):
                    conf_mats[out][c][li] += q[j][c]

        for out in outlets:
            for c in range(3):
                row_sum = sum(conf_mats[out][c])
                conf_mats[out][c] = [v / row_sum for v in conf_mats[out][c]]

        # E-step in log-space
        max_diff = 0.0
        new_q: List[List[float]] = []
        for j, pairs in enumerate(item_obs):
            log_p = []
            for c in range(3):
                val = math.log(max(pi[c], 1e-12))
                for out, li in pairs:
                    val += math.log(max(conf_mats[out][c][li], 1e-12))
                log_p.append(val)
            m = max(log_p)
            exp_p = [math.exp(v - m) for v in log_p]
            s = sum(exp_p) or 1.0
            row = [v / s for v in exp_p]
            max_diff = max(max_diff, max(abs(row[c] - q[j][c]) for c in range(3)))
            new_q.append(row)
        q = new_q
        if max_diff < tol:
            break

    preds: List[StandardizedPrediction] = []
    for it, row in zip(items, q):
        probs3 = {CLASSES_3[c]: row[c] for c in range(3)}
        lbl = max(CLASSES_3, key=lambda c: probs3[c])
        score = probs3["positive"] - probs3["negative"]
        preds.append(StandardizedPrediction(it["event_id"], it["entity_id"], lbl, score, _pad4(probs3)))
    return preds


# ── 4. TruthFinder (Yin et al., 2007) ─────────────────────────────────────
def run_truthfinder(
    items: Sequence[Mapping[str, Any]],
    init_trust: float = 0.9,
    rho: float = 0.5,
    gamma: float = 0.3,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> List[StandardizedPrediction]:
    """TruthFinder iterative trust and fact confidence estimation."""
    if not items:
        return []

    outlets = sorted({str(o["outlet"]) for it in items for o in it["observations"]})
    trust: Dict[str, float] = {o: init_trust for o in outlets}
    # Polarity implication matrix between candidate labels on the same event-entity
    imp = {
        ("positive", "positive"): 0.0, ("positive", "negative"): -1.0, ("positive", "neutral"): -0.3,
        ("negative", "positive"): -1.0, ("negative", "negative"): 0.0, ("negative", "neutral"): -0.3,
        ("neutral", "positive"): -0.3, ("neutral", "negative"): -0.3, ("neutral", "neutral"): 0.0,
    }

    fact_probs: List[Dict[str, float]] = [{c: 1.0 / 3 for c in CLASSES_3} for _ in items]

    for _ in range(max_iter):
        outlet_beliefs: Dict[str, List[float]] = defaultdict(list)
        new_fact_probs: List[Dict[str, float]] = []

        for it in items:
            obs = it["observations"]
            if not obs:
                new_fact_probs.append({c: (1.0 if c == "neutral" else 0.0) for c in CLASSES_3})
                continue

            # Step A: Source trustworthiness weights tau(w) = -ln(1 - t(w))
            sigma = {c: 0.0 for c in CLASSES_3}
            for o in obs:
                lbl = str(o["label"]).lower()
                t_w = max(1e-4, min(0.9999, trust[str(o["outlet"])]))
                tau_w = -math.log(1.0 - t_w)
                if lbl in sigma:
                    sigma[lbl] += tau_w

            # Inter-fact implication adjustment (Yin et al. Eq. 3)
            adj = {}
            for c in CLASSES_3:
                adj[c] = sigma[c] + rho * sum(sigma[c2] * imp[(c2, c)] for c2 in CLASSES_3 if c2 != c)

            raw_s = {c: 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, gamma * adj[c])))) for c in CLASSES_3}
            z = sum(raw_s.values()) or 1.0
            norm_s = {c: raw_s[c] / z for c in CLASSES_3}
            new_fact_probs.append(norm_s)

            for o in obs:
                lbl = str(o["label"]).lower()
                outlet_beliefs[str(o["outlet"])].append(norm_s.get(lbl, norm_s["neutral"]))

        max_diff = 0.0
        for out in outlets:
            vals = outlet_beliefs.get(out)
            if vals:
                new_t = sum(vals) / len(vals)
                max_diff = max(max_diff, abs(new_t - trust[out]))
                trust[out] = new_t
        fact_probs = new_fact_probs
        if max_diff < tol:
            break

    preds: List[StandardizedPrediction] = []
    for it, p3 in zip(items, fact_probs):
        lbl = max(CLASSES_3, key=lambda c: p3[c])
        score = p3["positive"] - p3["negative"]
        preds.append(StandardizedPrediction(it["event_id"], it["entity_id"], lbl, score, _pad4(p3)))
    return preds


# ── 5. CRH (Li et al., 2014) ──────────────────────────────────────────────
def run_crh(
    items: Sequence[Mapping[str, Any]],
    max_iter: int = 50,
    tol: float = 1e-6,
    eps: float = 1e-5,
) -> List[StandardizedPrediction]:
    """Conflict Resolution on Heterogeneous Data (Li et al., KDD 2014).

    Minimizes weighted loss across sources subject to sum_s exp(-w_s) = 1.
    Normalizes loss by source observation count so missingness does not penalize active outlets.
    """
    if not items:
        return []

    outlets = sorted({str(o["outlet"]) for it in items for o in it["observations"]})
    weights: Dict[str, float] = {o: 1.0 for o in outlets}
    truths: List[float] = [0.0] * len(items)

    for _ in range(max_iter):
        # 1. Update continuous object truths v_j^* given weights
        new_truths: List[float] = []
        for it in items:
            obs = it["observations"]
            if not obs:
                new_truths.append(0.0)
                continue
            num = 0.0
            den = 0.0
            for o in obs:
                w = weights[str(o["outlet"])]
                x = signed_impact(o["label"], o.get("confidence", 0.5))
                num += w * x
                den += w
            new_truths.append(num / den if den > 0 else 0.0)

        # 2. Compute normalized per-source loss and update CRH logarithmic weights
        loss_sum: Dict[str, float] = {o: 0.0 for o in outlets}
        count_sum: Dict[str, int] = {o: 0 for o in outlets}
        for it, v in zip(items, new_truths):
            for o in it["observations"]:
                out = str(o["outlet"])
                x = signed_impact(o["label"], o.get("confidence", 0.5))
                loss_sum[out] += (v - x) ** 2
                count_sum[out] += 1

        mean_losses = {
            out: max(eps, loss_sum[out] / max(1, count_sum[out]))
            for out in outlets
        }
        total_loss = sum(mean_losses.values()) or 1.0
        new_weights = {
            out: max(0.05, -math.log(mean_losses[out] / total_loss))
            for out in outlets
        }
        diff = max(abs(new_truths[i] - truths[i]) for i in range(len(items)))
        truths = new_truths
        weights = new_weights
        if diff < tol:
            break

    preds: List[StandardizedPrediction] = []
    for it, v in zip(items, truths):
        if v >= 0.15:
            lbl = "positive"
        elif v <= -0.15:
            lbl = "negative"
        else:
            lbl = "neutral"
        # Calibrated softmax around signed distance to prototypes (+0.75, -0.75, 0.0)
        dists = {"positive": (v - 0.75) ** 2, "negative": (v + 0.75) ** 2, "neutral": (v - 0.0) ** 2}
        exp_d = {c: math.exp(-3.0 * dists[c]) for c in CLASSES_3}
        z = sum(exp_d.values())
        probs3 = {c: exp_d[c] / z for c in CLASSES_3}
        preds.append(StandardizedPrediction(it["event_id"], it["entity_id"], lbl, v, _pad4(probs3)))
    return preds


# ── 6. Sacred Consensus v1 (Production Reference) ─────────────────────────
def run_sacred_consensus_v1(
    items: Sequence[Mapping[str, Any]],
) -> Tuple[List[StandardizedPrediction], Dict[str, Dict[str, Any]]]:
    """Run the unmodified production Sacred Consensus v1 (`consensus/aggregate.py`)."""
    events_claims: Dict[int, Dict[int, List[Tuple[str, str, float, str]]]] = defaultdict(lambda: defaultdict(list))
    event_ts: Dict[int, datetime] = {}

    for idx, it in enumerate(items):
        eid = int(it["event_id"])
        kid = int(it["entity_id"])
        if eid not in event_ts:
            event_ts[eid] = it.get("timestamp") or datetime(2026, 1, 1 + (idx % 28))
        for o in it["observations"]:
            events_claims[eid][kid].append(
                (str(o["outlet"]), str(o["label"]), float(o.get("confidence", 0.5)), str(o.get("text", "")))
            )

    res_list, trust_state = aggregate_events_chronologically(events_claims, event_timestamps=event_ts)
    by_pair = {(r.event_id, r.entity_id): r for r in res_list}

    preds: List[StandardizedPrediction] = []
    for it in items:
        r = by_pair[(int(it["event_id"]), int(it["entity_id"]))]
        lbl = r.consensus_label
        v = r.sacred_score
        # Convert score + disagreement into proper 4-class belief distribution
        d = r.disagreement_score
        mix_p = d if lbl == "mixed" else min(0.45, 0.5 * d)
        rem = 1.0 - mix_p
        dists = {"positive": (v - 0.7) ** 2, "negative": (v + 0.7) ** 2, "neutral": (v - 0.0) ** 2}
        exp_d = {c: math.exp(-2.5 * dists[c]) for c in CLASSES_3}
        z = sum(exp_d.values())
        probs4 = {c: rem * exp_d[c] / z for c in CLASSES_3}
        probs4["mixed"] = mix_p
        preds.append(StandardizedPrediction(it["event_id"], it["entity_id"], lbl, v, probs4))
    return preds, trust_state


# ── 7. Sacred Consensus v2 (Research Prototype From Formalization) ────────
def run_sacred_consensus_v2(
    items: Sequence[Mapping[str, Any]],
    alpha_0: float = 2.0,
    beta_0: float = 3.0,
    eta: float = 1.5,
    kappa: float = 1.0,
    half_life_days: float = 30.0,
    tau_auth: float = 0.65,
    tau_block: float = 0.40,
    tau_recover: float = 0.48,
    tau_mixed: float = 0.58,
    tau_bipolar: float = 0.38,
    cusum_drift: float = 0.35,
    cusum_limit: float = 1.20,
) -> Tuple[List[StandardizedPrediction], Dict[str, Dict[str, Any]]]:
    """Run Proposed Sacred Consensus v2 (Section 5 of sacred_consensus_formalization.md)."""
    by_event: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    event_ts: Dict[int, datetime] = {}
    for idx, it in enumerate(items):
        eid = int(it["event_id"])
        by_event[eid].append(it)
        if eid not in event_ts:
            event_ts[eid] = it.get("timestamp") or datetime(2026, 1, 1 + (idx % 28))

    state: Dict[str, Dict[str, Any]] = {}
    res_by_pair: Dict[Tuple[int, int], StandardizedPrediction] = {}

    for eid in sorted(by_event.keys(), key=lambda e: (event_ts[e], e)):
        e_items = sorted(by_event[eid], key=lambda x: int(x["entity_id"]))
        tau_e = event_ts[eid]

        # Collapse intra-outlet observations per entity while preserving probability distributions
        collapsed_map: Dict[int, List[Tuple[str, Dict[str, float], str]]] = {}
        syn_map: Dict[int, Tuple[List[float], int]] = {}
        all_outlets = set()

        for it in e_items:
            kid = int(it["entity_id"])
            by_out: Dict[str, List[Tuple[Dict[str, float], str]]] = defaultdict(list)
            for o in it["observations"]:
                out = str(o["outlet"])
                all_outlets.add(out)
                by_out[out].append((_obs_probs(o), str(o.get("text", ""))))

            c_list: List[Tuple[str, Dict[str, float], str]] = []
            for out in sorted(by_out.keys()):
                entries = by_out[out]
                mean_p = {c: sum(e[0][c] for e in entries) / len(entries) for c in CLASSES_3}
                rep_txt = next((e[1] for e in entries if e[1]), "")
                c_list.append((out, mean_p, rep_txt))
            collapsed_map[kid] = c_list

            texts = [x[2] for x in c_list]
            if sum(1 for t in texts if t and t.strip()) >= 2:
                syn_map[kid] = compute_syndication_factors(texts)
            else:
                syn_map[kid] = ([1.0] * len(c_list), len(c_list))

        # Freeze pre-event weights after continuous-time decay
        w_pre: Dict[str, float] = {}
        for out in sorted(all_outlets):
            if out not in state:
                state[out] = {
                    "alpha": alpha_0, "beta": beta_0, "status": "watchlist",
                    "cusum": 0.0, "last_ts": None, "claims": 0, "drifts": 0,
                }
            st = state[out]
            if st["last_ts"] is not None:
                dt_days = max(0.0, (tau_e - st["last_ts"]).total_seconds() / 86400.0)
                decay = 2.0 ** (-dt_days / half_life_days)
                st["alpha"] = alpha_0 + decay * (st["alpha"] - alpha_0)
                st["beta"] = beta_0 + decay * (st["beta"] - beta_0)

            a_v, b_v = st["alpha"], st["beta"]
            t_hat = a_v / (a_v + b_v)
            sigma = math.sqrt((a_v * b_v) / (((a_v + b_v) ** 2) * (a_v + b_v + 1.0)))
            t_lcb = max(0.0, t_hat - kappa * sigma)
            w_pre[out] = 0.0 if st["status"] == "blocked" else (t_lcb ** eta)

        # Score entities symmetrically with frozen weights
        outlet_updates: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        for it in e_items:
            kid = int(it["entity_id"])
            c_list = collapsed_map[kid]
            syn_factors, indep_count = syn_map[kid]

            w_eff = [w_pre[c[0]] * sf for c, sf in zip(c_list, syn_factors)]
            tot_w = sum(w_eff)

            if tot_w == 0.0:
                # Strict shadow safety: do NOT resurrect blocked sources if all are blocked;
                # fall back cleanly with neutral score & max uncertainty if empty active pool
                probs4 = {"positive": 0.25, "negative": 0.25, "neutral": 0.25, "mixed": 0.25}
                res_by_pair[(eid, kid)] = StandardizedPrediction(eid, kid, "neutral", 0.0, probs4)
                continue

            p_bar = {
                cls: sum(w * x[1][cls] for x, w in zip(c_list, w_eff)) / tot_w
                for cls in CLASSES_3
            }
            s_ek = p_bar["positive"] - p_bar["negative"]
            h_bar = -sum(p * math.log2(p) for p in p_bar.values() if p > 0)
            h_within = sum(
                w * (-sum(pv * math.log2(pv) for pv in x[1].values() if pv > 0))
                for x, w in zip(c_list, w_eff)
            ) / tot_w
            jsd_norm = max(0.0, min(1.0, (h_bar - h_within) / math.log2(3.0)))
            var_norm = sum(w * (((x[1]["positive"] - x[1]["negative"]) - s_ek) ** 2) for x, w in zip(c_list, w_eff)) / tot_w
            d_ek = max(0.0, min(1.0, 0.5 * (jsd_norm + min(1.0, var_norm))))

            is_mixed = (d_ek >= tau_mixed) or (min(p_bar["positive"], p_bar["negative"]) >= tau_bipolar)
            if is_mixed:
                y_hat = "mixed"
                mix_prob = max(0.55, d_ek)
            else:
                y_hat = max(CLASSES_3, key=lambda c: p_bar[c])
                mix_prob = min(0.35, 0.4 * d_ek)

            probs4 = _pad4(p_bar, mix_prob=mix_prob)
            res_by_pair[(eid, kid)] = StandardizedPrediction(eid, kid, y_hat, s_ek, probs4)

            # Shadow corroboration update collects residuals for ALL outlets (even blocked!)
            for (out, p_o, _), sf in zip(c_list, syn_factors):
                state[out]["claims"] += 1
                if indep_count >= 2:
                    s_o = p_o["positive"] - p_o["negative"]
                    a_eko = 1.0 - 0.5 * abs(s_o - s_ek)
                    if abs(s_o - s_ek) >= 0.85:
                        state[out]["drifts"] += 1
                    gate = (1.0 - d_ek) * sf
                    outlet_updates[out].append((a_eko, gate))

        # Single event-level Beta + CUSUM update per corroborated outlet
        for out in sorted(outlet_updates.keys()):
            pairs = outlet_updates[out]
            a_event = sum(a for a, _ in pairs) / len(pairs)
            nu_event = sum(g for _, g in pairs) / len(pairs)
            st = state[out]
            st["alpha"] += nu_event * a_event
            st["beta"] += nu_event * (1.0 - a_event)

            err = 1.0 - a_event
            st["cusum"] = max(0.0, st["cusum"] + (err - cusum_drift))
            if st["cusum"] >= cusum_limit:
                st["alpha"] = alpha_0 + 0.35 * (st["alpha"] - alpha_0)
                st["beta"] = beta_0 + 0.35 * (st["beta"] - beta_0)
                st["status"] = "blocked"
                st["cusum"] = 0.0
            else:
                t_new = st["alpha"] / (st["alpha"] + st["beta"])
                if st["status"] == "blocked":
                    if t_new >= tau_recover:
                        st["status"] = "watchlist"
                else:
                    if t_new < tau_block:
                        st["status"] = "blocked"
                    elif t_new >= tau_auth:
                        st["status"] = "authenticated"
                    else:
                        st["status"] = "watchlist"
            st["last_ts"] = tau_e

    for out, st in state.items():
        st["trust_score"] = st["alpha"] / (st["alpha"] + st["beta"])

    return [res_by_pair[(int(it["event_id"]), int(it["entity_id"]))] for it in items], state
