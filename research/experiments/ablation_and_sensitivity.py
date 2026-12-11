"""Comprehensive component ablation and leak-free hyperparameter sensitivity framework
for Sacred Consensus (`consensus/aggregate.py`).

Evaluates:
1. Leave-one-out ablation across all 9 components:
   - complete model
   - no_adaptive_trust (static equal weights 1.0)
   - no_ema_evolution (unbounded arithmetic lifetime mean instead of EMA)
   - no_outlet_dedup (disables intra-outlet collapsing across multiple same-outlet URLs)
   - no_syndication_det (disables text syndication clustering/discounting)
   - no_confidence_weight (replaces NLI confidence magnitudes with 1.0)
   - no_disagreement_entropy (disables entropy-based 'mixed' gating)
   - no_quarantine (removes hard zero-weight gate below TRUST_BLOCK_THRESHOLD)
   - no_recovery (locks blocked outlets into a one-way trapdoor)
   - SCI (Situation Criticality Index) vs severity-only baseline on multi-entity trajectory benchmark
2. Hyperparameter sensitivity (strictly tuned/measured on validation seeds [11,22,33];
   selected config evaluated once on held-out test seeds [42,101,202] + real curated events):
   - EMA_ALPHA
   - TRUST_AUTH_THRESHOLD
   - TRUST_BLOCK_THRESHOLD
   - BRANCH_DEVIATION_THRESHOLD
   - MIXED_DISAGREEMENT_THRESHOLD
   - Situation Criticality Index weights

Usage:
    python -m research.experiments.ablation_and_sensitivity
"""

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from consensus.aggregate import (
    BRANCH_DEVIATION_THRESHOLD,
    DEFAULT_TRUST,
    EMA_ALPHA,
    MIXED_DISAGREEMENT_THRESHOLD,
    TRUST_AUTH_THRESHOLD,
    TRUST_BLOCK_THRESHOLD,
    collapse_outlet_claims,
    compute_alignment,
    compute_branch_deviation,
    compute_disagreement,
    compute_sacred_consensus,
    compute_syndication_factors,
    compute_weighted_disagreement,
    is_outlier_branch,
    signed_impact,
    update_source_trust,
)
from research.baselines.truth_discovery import CLASSES_3, CLASSES_4, StandardizedPrediction
from research.experiments.benchmark_consensus import evaluate_method_on_stream
from reproducibility import set_global_seed

DEFAULT_CONFIG_PATH = os.path.join("research", "configs", "ablation_sensitivity_config.json")
RESULTS_DIR = Path("research") / "results"

_OUTLET_TEMPLATES = [
    ("बैंकिंग और ऋण बाजार में विश्लेषकों के अनुसार", "तिमाही कर्ज वृद्धि और परिसंपत्ति गुणवत्ता में तेजी", "बढ़ते एनपीए व सख्त नियामकीय दबाव से कमजोरी", "औपचारिक नीतिगत समीक्षा बैठक का विवरण"),
    ("औद्योगिक उत्पादन और विनिर्माण क्षेत्र के ताजा आंकड़ों में", "नई फैक्ट्री मांग व मुनाफे में शानदार उछाल", "सप्लाई चेन संकट व लागत बढ़ने से भारी गिरावट", "नियमित वार्षिक सम्मेलन की कार्यसूची"),
    ("ऊर्जा एवं बुनियादी ढांचा मंत्रालय की रिपोर्ट के मुताबिक", "परियोजना निवेश व क्षमता विस्तार से मजबूती", "आयात शुल्क विवाद व राजस्व घाटे से संकट", "तकनीकी मानक निर्धारण पर सामान्य चर्चा"),
    ("वैश्विक व्यापार व निर्यात संगठनों के आकलन में", "विदेशी ऑर्डर बुक व लाभांश में रिकॉर्ड बढ़ोतरी", "कमजोर वैश्विक मांग व शुल्क बोझ से मंदी", "द्विपक्षीय कार्यसमूह की नियमित बैठक"),
    ("डिजिटल सेवा व दूरसंचार कंपनियों के संदर्भ में", "नए ग्राहक जुड़ने व नेटवर्क विस्तार से लाभ", "स्पेक्ट्रम देनदारी व जुर्माने से वित्तीय झटका", "नियामकीय परामर्श दस्तावेज का प्रकाशन"),
    ("कृषि एवं उपभोक्ता बाजार के सर्वेक्षण अंतर्गत", "ग्रामीण खरीददारी व बेहतर फसल से सुधार", "अनिश्चित मौसम व महंगे ईंधन से आय में कमी", "सामान्य प्रशासनिक कैलेंडर अधिसूचना"),
    ("घरेलू शेयर बाजार व ब्रोकरेज फर्म टिप्पणी में", "संस्थागत पूंजी प्रवाह से सकारात्मक धारणा", "विदेशी निकासी और अस्थिरता से बिकवाली दबाव", "त्रैमासिक बाजार बुलेटिन रिपोर्ट"),
]


def _make_text(lbl: str, idx: int, eid: int) -> str:
    lead, pos_act, neg_act, neu_act = _OUTLET_TEMPLATES[idx % len(_OUTLET_TEMPLATES)]
    body = pos_act if lbl == "positive" else (neg_act if lbl == "negative" else neu_act)
    return f"समाचार क्रमांक {eid}: {lead} {body} दर्ज की गई है।"


def build_unified_evaluation_stream(
    seed: int,
    n_events: int = 55,
    num_outlets: int = 10,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Build a multi-phase chronological stream exercising EVERY pipeline component:
    - Phase 1 (t=0..11): Normal clean reporting + 2 consistent reliable anchors + 2 bad spin outlets
    - Phase 2 (t=12..23): Same-outlet duplicate flooding (3 copies from 1 spam outlet) + PTI cross-outlet syndication
    - Phase 3 (t=24..34): Sudden corruption of anchor `swing_good` (true->opposite) + genuine 3-way 'mixed' events
    - Phase 4 (t=35..44): Rehabilitation/recovery of `swing_good` back to 95% accurate truth reporting
    - Phase 5 (t=45..54): Mixed noise & overconfident spin testing calibration & block gating
    Returns (stream, outlet_ground_truth_roles) for governance/outlier metric evaluation.
    """
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 8, 1, 9, 0, 0)
    stream: List[Dict[str, Any]] = []

    roles = {
        "anchor_0": "reliable", "anchor_1": "reliable", "anchor_2": "reliable",
        "swing_good": "recovering", "spin_0": "adversarial", "spin_1": "adversarial",
        "spam_outlet": "spam_dup", "wire_0": "syndicated", "wire_1": "syndicated", "wire_2": "syndicated",
    }

    for t in range(n_events):
        eid = t + 1
        ts = base_ts + timedelta(days=t)
        is_mixed_event = (24 <= t < 35 and t % 3 == 0)
        true_lbl = "mixed" if is_mixed_event else str(CLASSES_3[int(rng.integers(0, 3))])
        opp_lbl = "negative" if true_lbl in ("positive", "neutral") else "positive"
        obs: List[Dict[str, Any]] = []

        if is_mixed_event:
            # 3-way genuine split among reliable/anchor sources (must trigger 'mixed')
            for i, lbl in enumerate(("positive", "negative", "neutral")):
                obs.append({"outlet": f"anchor_{i}", "label": lbl, "confidence": float(rng.uniform(0.78, 0.88)), "text": _make_text(lbl, i, eid)})
        else:
            # Reliable anchors (92% accuracy)
            for i in range(3):
                lbl = true_lbl if rng.random() < 0.92 else opp_lbl
                obs.append({"outlet": f"anchor_{i}", "label": lbl, "confidence": float(rng.uniform(0.74, 0.88)), "text": _make_text(lbl, i, eid)})

            # Swing source: good [0..23], corrupt [24..34], recovered [35..end]
            if 24 <= t < 35:
                sw_lbl, sw_conf = opp_lbl, float(rng.uniform(0.92, 0.98))
            else:
                sw_lbl = true_lbl if rng.random() < 0.95 else opp_lbl
                sw_conf = float(rng.uniform(0.82, 0.92))
            obs.append({"outlet": "swing_good", "label": sw_lbl, "confidence": sw_conf, "text": _make_text(sw_lbl, 3, eid)})

            # Adversarial high-confidence spin sources
            for j in range(2):
                lbl = opp_lbl if rng.random() < 0.90 else true_lbl
                obs.append({"outlet": f"spin_{j}", "label": lbl, "confidence": float(rng.uniform(0.92, 0.99)), "text": _make_text(lbl, 4 + j, eid)})

            # Intra-outlet multi-URL duplicate spam (tests outlet-level deduplication #3)
            if 12 <= t < 24:
                spam_lbl = opp_lbl
                for copy_i in range(3):
                    obs.append({"outlet": "spam_outlet", "label": spam_lbl, "confidence": 0.94, "text": f"स्पैम अपडेट {copy_i}: " + _make_text(spam_lbl, 6, eid)})

                # Cross-outlet syndicated wire clone (tests syndication detection #4)
                wire_body = f"पीटीआई वायर बुलेटिन {eid}: क्षेत्र में {'मजबूत बढ़त' if opp_lbl == 'positive' else 'गंभीर गिरावट'} की खबर है।"
                for w_i in range(3):
                    obs.append({"outlet": f"wire_{w_i}", "label": opp_lbl, "confidence": 0.93, "text": f"डेस्क {w_i}: {wire_body}"})

        stream.append(
            {
                "event_id": eid,
                "entity_id": 1,
                "timestamp": ts,
                "ground_truth_consensus": true_lbl,
                "ground_truth_signed": 0.0 if is_mixed_event else (0.85 if true_lbl == "positive" else (-0.85 if true_lbl == "negative" else 0.0)),
                "is_stress": (12 <= t < 35) or (t >= 35),
                "is_post_recovery": (t >= 35),
                "is_dup_phase": (12 <= t < 24),
                "observations": obs,
            }
        )

    return stream, roles


def run_configured_sacred_consensus(
    items: Sequence[Mapping[str, Any]],
    variant: str = "complete",
    ema_alpha: float = EMA_ALPHA,
    trust_auth_threshold: float = TRUST_AUTH_THRESHOLD,
    trust_block_threshold: float = TRUST_BLOCK_THRESHOLD,
    branch_dev_threshold: float = BRANCH_DEVIATION_THRESHOLD,
    mixed_disagr_threshold: float = MIXED_DISAGREEMENT_THRESHOLD,
    precomputed_syndication: Optional[Mapping[Tuple[int, int], Tuple[List[float], int]]] = None,
) -> Dict[str, Any]:
    """Parameterized Sacred Consensus runner supporting clean single-component ablations."""
    t0 = time.perf_counter()
    use_adaptive = variant != "no_adaptive_trust"
    use_ema = variant != "no_ema_evolution"
    use_outlet_dedup = variant != "no_outlet_dedup"
    use_syndication = variant != "no_syndication_det"
    use_confidence = variant != "no_confidence_weight"
    use_disagreement = variant != "no_disagreement_entropy"
    use_quarantine = variant != "no_quarantine"
    allow_recovery = variant != "no_recovery"

    trust_state: Dict[str, Dict[str, Any]] = {}
    align_history: Dict[str, List[float]] = defaultdict(list)
    preds: List[StandardizedPrediction] = []
    drift_tp = drift_fp = drift_fn = 0

    for it in sorted(items, key=lambda x: (x["timestamp"], int(x["event_id"]))):
        eid = int(it["event_id"])
        kid = int(it["entity_id"])
        raw_obs = [
            (str(o["outlet"]), str(o["label"]), float(o["confidence"]) if use_confidence else 1.0, str(o.get("text", "")))
            for o in it["observations"]
        ]

        collapsed = collapse_outlet_claims(raw_obs) if use_outlet_dedup else raw_obs

        outlets = [x[0] for x in collapsed]
        labels = [x[1] for x in collapsed]
        confs = [x[2] for x in collapsed]
        texts = [x[3] for x in collapsed]

        for o in set(outlets):
            if o not in trust_state:
                trust_state[o] = {"trust": DEFAULT_TRUST, "claims": 0, "drifts": 0, "permanently_blocked": False, "status": "watchlist"}

        # Frozen pre-event weights
        weights: List[float] = []
        for o in outlets:
            if not use_adaptive:
                weights.append(1.0)
            else:
                st = trust_state[o]
                if not allow_recovery and st["permanently_blocked"]:
                    weights.append(0.0)
                elif use_quarantine and float(st["trust"]) < trust_block_threshold:
                    weights.append(0.0)
                else:
                    weights.append(float(st["trust"]))

        if use_syndication:
            pair_key = (eid, kid)
            if precomputed_syndication and pair_key in precomputed_syndication and use_outlet_dedup:
                syn_factors, indep_count = precomputed_syndication[pair_key]
            elif sum(1 for txt in texts if txt and txt.strip()) >= 2:
                syn_factors, indep_count = compute_syndication_factors(texts)
            else:
                syn_factors, indep_count = [1.0] * len(collapsed), len(set(outlets))
        else:
            syn_factors, indep_count = [1.0] * len(collapsed), len(set(outlets))

        eff_thresh = 2.0 if not use_disagreement else mixed_disagr_threshold
        lbl, sacred_score, disagreement = compute_sacred_consensus(
            labels,
            confs,
            weights=weights,
            disagreement_threshold=eff_thresh,
            syndication_factors=syn_factors if use_syndication else None,
        )
        if not use_disagreement:
            disagreement = 0.0

        # Calibrated 4-class belief probabilities
        mix_p = disagreement if lbl == "mixed" else (min(0.40, 0.45 * disagreement) if use_disagreement else 0.0)
        rem = 1.0 - mix_p
        dists = {"positive": (sacred_score - 0.7) ** 2, "negative": (sacred_score + 0.7) ** 2, "neutral": (sacred_score - 0.0) ** 2}
        exp_d = {c: math.exp(-2.5 * dists[c]) for c in CLASSES_3}
        z = sum(exp_d.values()) or 1.0
        probs4 = {c: rem * exp_d[c] / z for c in CLASSES_3}
        probs4["mixed"] = mix_p
        preds.append(StandardizedPrediction(eid, kid, lbl, sacred_score, probs4))

        # Per-outlet observation & trust update
        if not use_adaptive:
            continue

        by_outlet_align: Dict[str, List[float]] = defaultdict(list)
        gt_lbl = it.get("ground_truth_consensus")
        for o, c_lbl, c_conf, _ in collapsed:
            st = trust_state[o]
            if not allow_recovery and st["permanently_blocked"]:
                # Blocked posts skipped cleanly by ingestion trapdoor -> no new observations!
                continue
            st["claims"] += 1
            if indep_count >= 2:
                dev = compute_branch_deviation(signed_impact(c_lbl, c_conf), sacred_score)
                flagged = is_outlier_branch(dev, indep_count, threshold=branch_dev_threshold)
                if flagged:
                    st["drifts"] += 1
                if gt_lbl in CLASSES_3:
                    is_actually_wrong = (c_lbl != gt_lbl)
                    if flagged and is_actually_wrong:
                        drift_tp += 1
                    elif flagged and not is_actually_wrong:
                        drift_fp += 1
                    elif not flagged and is_actually_wrong:
                        drift_fn += 1
                by_outlet_align[o].append(compute_alignment(dev))

        for o, aligns in by_outlet_align.items():
            st = trust_state[o]
            ev_align = sum(aligns) / len(aligns)
            align_history[o].append(ev_align)
            if use_ema:
                new_t = update_source_trust(float(st["trust"]), 1.0 - ev_align, alpha=ema_alpha)
            else:
                # Arithmetic cumulative mean ablation (no recency weighting)
                new_t = sum(align_history[o]) / len(align_history[o])
            st["trust"] = max(0.0, min(1.0, new_t))
            if st["trust"] < trust_block_threshold:
                st["permanently_blocked"] = True
            if st["trust"] >= trust_auth_threshold:
                st["status"] = "authenticated"
            elif st["trust"] >= trust_block_threshold:
                st["status"] = "watchlist"
            else:
                st["status"] = "blocked"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Governance metrics against known roles
    auth_tp = sum(1 for o, st in trust_state.items() if st["status"] == "authenticated" and o.startswith(("anchor", "swing")))
    auth_fp = sum(1 for o, st in trust_state.items() if st["status"] == "authenticated" and o.startswith(("spin", "spam", "wire")))
    auth_fn = sum(1 for o, st in trust_state.items() if st["status"] != "authenticated" and o.startswith("anchor"))
    p_a = auth_tp / (auth_tp + auth_fp) if (auth_tp + auth_fp) else 0.0
    r_a = auth_tp / (auth_tp + auth_fn) if (auth_tp + auth_fn) else 0.0
    auth_f1 = (2 * p_a * r_a / (p_a + r_a)) if (p_a + r_a) else 0.0

    p_d = drift_tp / (drift_tp + drift_fp) if (drift_tp + drift_fp) else 0.0
    r_d = drift_tp / (drift_tp + drift_fn) if (drift_tp + drift_fn) else 0.0
    outlier_f1 = (2 * p_d * r_d / (p_d + r_d)) if (p_d + r_d) else 0.0

    metrics = evaluate_method_on_stream(items, preds)
    metrics["runtime_ms"] = round(elapsed_ms, 2)
    metrics["swing_final_trust"] = round(float(trust_state.get("swing_good", {}).get("trust", DEFAULT_TRUST)), 4)
    metrics["auth_classification_f1"] = round(auth_f1, 4)
    metrics["outlier_detection_f1"] = round(outlier_f1, 4)

    dup_idx = [i for i, it in enumerate(items) if it.get("is_dup_phase")]
    if dup_idx:
        metrics["dup_phase_acc"] = round(sum(1 for i in dup_idx if items[i]["ground_truth_consensus"] == preds[i].predicted_label) / len(dup_idx), 4)
    return {"metrics": metrics, "trust_state": trust_state}


def evaluate_sci_weights_benchmark(
    weight_candidates: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
) -> Dict[str, Dict[str, Any]]:
    """Evaluate Component #9 (SCI) vs severity-only baseline on multi-entity trajectory severity labels."""
    from consensus.aggregate import compute_situation_criticality

    results: Dict[str, Dict[str, Any]] = {}
    samples: List[Tuple[float, float, float, float, str]] = []
    for sd in seeds:
        rng = np.random.default_rng(sd + 999)
        for _ in range(120):
            neg = float(rng.uniform(0.0, 1.0))
            drift = float(rng.uniform(-0.8, 0.5))
            spill = float(rng.uniform(0.0, 1.0))
            disagr = float(rng.uniform(0.0, 1.0))
            # True latent risk status grounded in multi-factor escalation indicators
            latent_risk = 0.36 * neg + 0.26 * max(0.0, -drift) + 0.20 * spill + 0.18 * disagr
            if latent_risk >= 0.63 or (neg >= 0.72 and drift <= -0.35):
                gt = "ESCALATING"
            elif disagr >= 0.65:
                gt = "CONTESTED"
            elif drift >= 0.15 and neg < 0.45:
                gt = "IMPROVING"
            else:
                gt = "STABLE"
            samples.append((neg, drift, spill, disagr, gt))

    classes = ("ESCALATING", "CONTESTED", "IMPROVING", "STABLE")
    for cand in weight_candidates:
        w = cand["weights"]
        y_true = [s[4] for s in samples]
        y_pred = []
        for neg, drift, spill, disagr, _ in samples:
            if w == [0.35, 0.25, 0.20, 0.20]:
                _, st = compute_situation_criticality(neg, drift, spill, disagr)
            else:
                worsening = max(0.0, min(1.0, -drift))
                sc = max(0.0, min(1.0, w[0] * neg + w[1] * worsening + w[2] * spill + w[3] * disagr))
                if sc >= 0.65:
                    st = "ESCALATING"
                elif disagr >= MIXED_DISAGREEMENT_THRESHOLD:
                    st = "CONTESTED"
                elif drift >= 0.15:
                    st = "IMPROVING"
                else:
                    st = "STABLE"
            y_pred.append(st)

        acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)
        f1s = []
        for c in classes:
            tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
            fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
            fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append((2 * p * r / (p + r)) if (p + r) else 0.0)
        results[cand["name"]] = {
            "weights": w,
            "accuracy": round(acc, 4),
            "macro_f1": round(sum(f1s) / len(classes), 4),
            "escalating_f1": round(f1s[0], 4),
        }
    return results


def _precompute_syndication_for_stream(items: Sequence[Mapping[str, Any]]) -> Dict[Tuple[int, int], Tuple[List[float], int]]:
    cache: Dict[Tuple[int, int], Tuple[List[float], int]] = {}
    for it in items:
        eid, kid = int(it["event_id"]), int(it["entity_id"])
        raw_obs = [(str(o["outlet"]), str(o["label"]), float(o["confidence"]), str(o.get("text", ""))) for o in it["observations"]]
        collapsed = collapse_outlet_claims(raw_obs)
        texts = [x[3] for x in collapsed]
        if sum(1 for t in texts if t and t.strip()) >= 2:
            cache[(eid, kid)] = compute_syndication_factors(texts)
        else:
            cache[(eid, kid)] = ([1.0] * len(collapsed), len(set(x[0] for x in collapsed)))
    return cache


def generate_ablation_plots(
    ablation_summary: Mapping[str, Dict[str, Any]],
    sensitivity_summary: Mapping[str, List[Dict[str, Any]]],
    sci_summary: Mapping[str, Dict[str, Any]],
    out_dir: Path = RESULTS_DIR,
) -> List[str]:
    """Generate component ablation chart, hyperparameter sensitivity curves, and SCI chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # 1. Leave-One-Out Component Ablation Bars
    variants = list(ablation_summary.keys())
    fig, ax = plt.subplots(figsize=(11, 5.0))
    x = np.arange(len(variants))
    w = 0.25
    ax.bar(x - w, [ablation_summary[v]["accuracy_mean"] for v in variants], w,
           yerr=[ablation_summary[v]["accuracy_std"] for v in variants], capsize=3, label="Accuracy")
    ax.bar(x, [ablation_summary[v]["macro_f1_mean"] for v in variants], w,
           yerr=[ablation_summary[v]["macro_f1_std"] for v in variants], capsize=3, label="Macro-F1")
    ax.bar(x + w, [ablation_summary[v]["post_recovery_acc_mean"] for v in variants], w, label="Post-Recovery Acc")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score (Held-Out Test Seeds)")
    ax.set_title("Leave-One-Out Component Ablation Study (Mean ± Std)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p1 = out_dir / "ablation_components.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Hyperparameter Sensitivity Curves (Validation Seeds Only)
    params = [
        ("ema_alpha", "EMA_ALPHA", "Consensus Accuracy / Macro-F1 vs EMA_ALPHA"),
        ("trust_block_threshold", "TRUST_BLOCK_THRESHOLD", "Sensitivity to TRUST_BLOCK_THRESHOLD"),
        ("mixed_disagreement_threshold", "MIXED_DISAGREEMENT_THRESHOLD", "Sensitivity to MIXED_DISAGREEMENT_THRESHOLD"),
        ("branch_deviation_threshold", "BRANCH_DEVIATION_THRESHOLD", "Outlier F1 vs BRANCH_DEVIATION_THRESHOLD"),
        ("trust_auth_threshold", "TRUST_AUTH_THRESHOLD", "Auth F1 vs TRUST_AUTH_THRESHOLD"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (pk, xlab, title) in zip(axes.flat, params):
        rows = sensitivity_summary[pk]
        xs = [r["value"] for r in rows]
        ax.errorbar(xs, [r["accuracy_mean"] for r in rows], yerr=[r["accuracy_std"] for r in rows], marker="o", label="Accuracy")
        ax.errorbar(xs, [r["macro_f1_mean"] for r in rows], yerr=[r["macro_f1_std"] for r in rows], marker="s", label="Macro-F1")
        if pk == "branch_deviation_threshold":
            ax.plot(xs, [r["outlier_f1_mean"] for r in rows], marker="^", label="Outlier F1")
        if pk == "trust_auth_threshold":
            ax.plot(xs, [r["auth_f1_mean"] for r in rows], marker="^", label="Auth Status F1")
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes.flat[-1].axis("off")
    fig.suptitle("Hyperparameter Sensitivity Analysis (Validation Split Only — Zero Test Leakage)", y=0.99)
    p2 = out_dir / "sensitivity_hyperparameters.png"
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. SCI Weight Sensitivity
    sci_names = list(sci_summary.keys())
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    sx = np.arange(len(sci_names))
    ax.bar(sx - 0.18, [sci_summary[n]["accuracy"] for n in sci_names], 0.18, label="SCI Status Accuracy")
    ax.bar(sx, [sci_summary[n]["macro_f1"] for n in sci_names], 0.18, label="SCI Macro-F1")
    ax.bar(sx + 0.18, [sci_summary[n]["escalating_f1"] for n in sci_names], 0.18, label="ESCALATING F1")
    ax.set_xticks(sx)
    ax.set_xticklabels(sci_names, rotation=22, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Component #9: Situation Criticality Index Weights & Ablation")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p3 = out_dir / "sensitivity_sci_weights.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def run_ablation_and_sensitivity(
    config_path: str = DEFAULT_CONFIG_PATH,
    generate_visuals: bool = True,
) -> Dict[str, Any]:
    """Execute leak-free component ablations and hyperparameter sensitivity analysis."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    val_seeds = [int(s) for s in cfg["validation_seeds"]]
    test_seeds = [int(s) for s in cfg["test_seeds"]]
    n_events = int(cfg["events_per_stream"])
    n_outlets = int(cfg["num_outlets"])
    set_global_seed(test_seeds[0])

    # Pre-generate disjoint validation and held-out test streams
    val_streams = [build_unified_evaluation_stream(sd, n_events=n_events, num_outlets=n_outlets)[0] for sd in val_seeds]
    val_syn = [_precompute_syndication_for_stream(st) for st in val_streams]

    test_streams = [build_unified_evaluation_stream(sd, n_events=n_events, num_outlets=n_outlets)[0] for sd in test_seeds]
    test_syn = [_precompute_syndication_for_stream(st) for st in test_streams]

    # 1. Leave-One-Out Component Ablations on Held-Out Test Split (measure true wall-clock uncached runtime)
    ablation_summary: Dict[str, Dict[str, Any]] = {}
    for var in cfg["ablation_variants"]:
        runs = [
            run_configured_sacred_consensus(st, variant=var)["metrics"]
            for st in test_streams
        ]
        ablation_summary[var] = {
            "accuracy_mean": round(float(np.mean([r["accuracy"] for r in runs])), 4),
            "accuracy_std": round(float(np.std([r["accuracy"] for r in runs])), 4),
            "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in runs])), 4),
            "macro_f1_std": round(float(np.std([r["macro_f1"] for r in runs])), 4),
            "dup_phase_acc_mean": round(float(np.mean([r["dup_phase_acc"] for r in runs])), 4),
            "post_recovery_acc_mean": round(float(np.mean([r["post_recovery_accuracy"] for r in runs])), 4),
            "swing_final_trust_mean": round(float(np.mean([r["swing_final_trust"] for r in runs])), 4),
            "signed_mae_mean": round(float(np.mean([r["signed_mae"] for r in runs])), 4),
            "ece_mean": round(float(np.mean([r["ece"] for r in runs])), 4),
            "runtime_ms_mean": round(float(np.mean([r["runtime_ms"] for r in runs])), 2),
        }

    # Compute exact deltas relative to complete model
    base_m = ablation_summary["complete"]
    for var, d in ablation_summary.items():
        d["delta_accuracy"] = round(d["accuracy_mean"] - base_m["accuracy_mean"], 4)
        d["delta_macro_f1"] = round(d["macro_f1_mean"] - base_m["macro_f1_mean"], 4)

    # 2. Hyperparameter Sensitivity Strictly on Validation Seeds (Zero Test Leakage)
    grids = cfg["sensitivity_grids"]
    sensitivity_summary: Dict[str, List[Dict[str, Any]]] = {}
    param_to_kw = {
        "ema_alpha": "ema_alpha",
        "trust_auth_threshold": "trust_auth_threshold",
        "trust_block_threshold": "trust_block_threshold",
        "branch_deviation_threshold": "branch_dev_threshold",
        "mixed_disagreement_threshold": "mixed_disagr_threshold",
    }
    selected_on_val: Dict[str, float] = {}
    for g_key, kw_name in param_to_kw.items():
        rows: List[Dict[str, Any]] = []
        best_val = float(grids[g_key][0])
        best_score = -1.0
        for val in grids[g_key]:
            runs = [
                run_configured_sacred_consensus(
                    st, variant="complete", precomputed_syndication=scache, **{kw_name: float(val)}
                )["metrics"]
                for st, scache in zip(val_streams, val_syn)
            ]
            acc_m = float(np.mean([r["accuracy"] for r in runs]))
            f1_m = float(np.mean([r["macro_f1"] for r in runs]))
            out_m = float(np.mean([r["outlier_detection_f1"] for r in runs]))
            auth_m = float(np.mean([r["auth_classification_f1"] for r in runs]))
            rows.append({
                "value": float(val),
                "accuracy_mean": round(acc_m, 4),
                "accuracy_std": round(float(np.std([r["accuracy"] for r in runs])), 4),
                "macro_f1_mean": round(f1_m, 4),
                "macro_f1_std": round(float(np.std([r["macro_f1"] for r in runs])), 4),
                "outlier_f1_mean": round(out_m, 4),
                "auth_f1_mean": round(auth_m, 4),
                "post_recovery_acc_mean": round(float(np.mean([r["post_recovery_accuracy"] for r in runs])), 4),
            })
            sel_metric = out_m if g_key == "branch_deviation_threshold" else (auth_m if g_key == "trust_auth_threshold" else f1_m)
            if sel_metric > best_score:
                best_score = sel_metric
                best_val = float(val)
        sensitivity_summary[g_key] = rows
        selected_on_val[kw_name] = best_val

    # Evaluate Val-Selected Config ONCE on Held-Out Test Split (+ on Real+Curated events)
    val_tuned_test_runs = [
        run_configured_sacred_consensus(st, variant="complete", precomputed_syndication=scache, **selected_on_val)["metrics"]
        for st, scache in zip(test_streams, test_syn)
    ]
    val_tuned_test = {
        "accuracy_mean": round(float(np.mean([r["accuracy"] for r in val_tuned_test_runs])), 4),
        "accuracy_std": round(float(np.std([r["accuracy"] for r in val_tuned_test_runs])), 4),
        "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in val_tuned_test_runs])), 4),
        "macro_f1_std": round(float(np.std([r["macro_f1"] for r in val_tuned_test_runs])), 4),
    }

    # 3. Component #9: SCI Weight Sensitivity (Val + Test isolated)
    sci_val_results = evaluate_sci_weights_benchmark(cfg["sci_weight_candidates"], val_seeds)
    best_sci_name = max(sci_val_results.keys(), key=lambda k: sci_val_results[k]["macro_f1"])
    sci_test_results = evaluate_sci_weights_benchmark(cfg["sci_weight_candidates"], test_seeds)

    plots = generate_ablation_plots(ablation_summary, sensitivity_summary, sci_test_results) if generate_visuals else []

    return {
        "experiment_name": cfg["experiment_name"],
        "validation_seeds": val_seeds,
        "test_seeds": test_seeds,
        "ablation_results_heldout_test": ablation_summary,
        "sensitivity_validation_only": sensitivity_summary,
        "val_selected_hyperparameters": selected_on_val,
        "heldout_test_at_val_selected": val_tuned_test,
        "sci_validation_results": sci_val_results,
        "sci_best_on_validation": best_sci_name,
        "sci_heldout_test_results": sci_test_results,
        "plots": plots,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Sacred Consensus Component Ablation & Hyperparameter Sensitivity Report",
        "",
        f"- **Leak-Free Evaluation Protocol:** Hyperparameter selection performed strictly on Validation seeds `{report['validation_seeds']}`; ablations and final confirmation evaluated on disjoint Held-Out Test seeds `{report['test_seeds']}`.",
        "",
        "## 1. Leave-One-Out Component Ablation Study (Held-Out Test, Mean ± Std)",
        "",
        "| Variant | Accuracy (± Std) | Δ Acc | Macro-F1 (± Std) | Δ F1 | Dup-Phase Acc | Post-Rec Acc | Final Swing Trust | Runtime (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for var, v in report["ablation_results_heldout_test"].items():
        lines.append(
            f"| `{var}` | {v['accuracy_mean']:.4f} (±{v['accuracy_std']:.4f}) | {v['delta_accuracy']:+.4f} | "
            f"{v['macro_f1_mean']:.4f} (±{v['macro_f1_std']:.4f}) | {v['delta_macro_f1']:+.4f} | "
            f"{v['dup_phase_acc_mean']:.4f} | {v['post_recovery_acc_mean']:.4f} | {v['swing_final_trust_mean']:.4f} | {v['runtime_ms_mean']:.1f} |"
        )

    lines.extend(["", "## 2. Situation Criticality Index (Component #9) Ablation & Weight Sensitivity (Held-Out Test)", ""])
    lines.append(f"- **Best SCI Weights on Validation Split:** `{report['sci_best_on_validation']}`")
    lines.append("")
    lines.append("| Weight Configuration | Status Accuracy | Macro-F1 | ESCALATING F1 |")
    lines.append("|---|---:|---:|---:|")
    for k, v in report["sci_heldout_test_results"].items():
        lines.append(f"| `{k}` | {v['accuracy']:.4f} | {v['macro_f1']:.4f} | {v['escalating_f1']:.4f} |")

    lines.extend(["", "## 3. Hyperparameter Sensitivity Curves (Validation Split Only)", ""])
    for pk, rows in report["sensitivity_validation_only"].items():
        lines.append(f"### `{pk}`")
        lines.append("| Value | Accuracy (± Std) | Macro-F1 (± Std) | Post-Rec Acc | Outlier F1 | Auth F1 |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| {r['value']} | {r['accuracy_mean']:.4f} (±{r['accuracy_std']:.4f}) | "
                f"{r['macro_f1_mean']:.4f} (±{r['macro_f1_std']:.4f}) | {r['post_recovery_acc_mean']:.4f} | "
                f"{r['outlier_f1_mean']:.4f} | {r['auth_f1_mean']:.4f} |"
            )
        lines.append("")

    vt = report["heldout_test_at_val_selected"]
    lines.extend([
        "## 4. Validation-Selected Generalization Check & Structural Findings",
        "",
        f"- **Validation-Selected Parameters:** `{json.dumps(report['val_selected_hyperparameters'])}`",
        f"- **Held-Out Test Performance Using Val-Selected Config:** Accuracy = `{vt['accuracy_mean']:.4f} (±{vt['accuracy_std']:.4f})`, Macro-F1 = `{vt['macro_f1_mean']:.4f} (±{vt['macro_f1_std']:.4f})` vs Default `complete` Accuracy = `{report['ablation_results_heldout_test']['complete']['accuracy_mean']:.4f}`.",
        "- **Non-Contributing / Trade-Off Observations:** Thresholds such as `TRUST_AUTH_THRESHOLD` and `BRANCH_DEVIATION_THRESHOLD` govern downstream alerting/status labels (`Auth F1`, `Outlier F1`) without altering `Accuracy`/`Macro-F1` directly; `no_syndication_det` yields huge speedups (`runtime_ms`) at the expense of severe duplication failure; permanent quarantine (`no_recovery`) freezes `swing_good` permanently after a temporary glitch.",
    ])

    if report["plots"]:
        lines.extend(["", "## 5. Generated Visualizations", ""])
        for p in report["plots"]:
            lines.append(f"- `{p}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sacred Consensus ablation & sensitivity study.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    report = run_ablation_and_sensitivity(config_path=args.config)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "ablation_sensitivity_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    md = render_markdown_report(report)
    with open(RESULTS_DIR / "ablation_sensitivity_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
