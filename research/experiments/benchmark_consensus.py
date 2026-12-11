"""Reproducible comparative evaluation of Sacred Consensus vs. Truth Discovery baselines.

Compares identically standardized inputs/outputs across:
- Simple Majority Voting
- Confidence-Weighted Voting
- Dawid-Skene (1979) EM
- TruthFinder (Yin et al., 2007)
- CRH (Li et al., 2014)
- Sacred Consensus v1 (production `consensus/aggregate.py`)
- Sacred Consensus v2 (research Beta-LCB + controversy-gated + CUSUM + shadow recovery)

Tracks evaluated:
- Real + curated multi-outlet Hindi events (24 events)
- Multi-seed controlled stress-test regimes (40 events x 5 seeds = 200 events/regime):
  1. syndicated_duplication (wire-copy flooding)
  2. correlated_faction (biased correlated bloc)
  3. truthful_minority (authentic minority dissent vs majority error)
  4. adversarial_sensationalist (high-confidence inverted spin)
  5. sudden_corruption_recovery (abrupt betrayal + rehabilitation)
  6. genuine_mixed_disagreement (contested mixed narratives)

Usage:
    python -m research.experiments.benchmark_consensus
"""

import argparse
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from research.baselines.truth_discovery import (
    CLASSES_3,
    CLASSES_4,
    StandardizedPrediction,
    run_confidence_weighted_voting,
    run_crh,
    run_dawid_skene,
    run_majority_voting,
    run_sacred_consensus_v1,
    run_sacred_consensus_v2,
    run_truthfinder,
)
from reproducibility import set_global_seed

DEFAULT_CONFIG_PATH = os.path.join("research", "configs", "consensus_benchmark_config.json")
RESULTS_DIR = Path("research") / "results"

_POSITIVE_TEMPLATE_TEXTS = [
    "बाजार में मजबूत बढ़त और निवेशकों का भरोसा बढ़ने से शेयर उछले।",
    "रिकॉर्ड तिमाही नतीजों के बाद प्रमुख कंपनियों में जोरदार खरीदारी दिखी।",
    "सरकारी प्रोत्साहन पैकेज से उद्योग और रोजगार को सीधा लाभ मिलने की उम्मीद है।",
]
_NEGATIVE_TEMPLATE_TEXTS = [
    "ब्याज दर बढ़ने और नियामकीय दबाव से कंपनियों के मुनाफे पर गंभीर संकट मंडराया।",
    "बिकवाली के दबाव में प्रमुख सूचकांक फिसले और निवेशकों को भारी नुकसान हुआ।",
    "सप्लाई चेन बाधा और ऊंची लागत से सेक्टर में गिरावट गहराती दिख रही है।",
]
_NEUTRAL_TEMPLATE_TEXTS = [
    "समिति की नियमित समीक्षा बैठक में तिमाही आंकड़ों और नीति दस्तावेजों पर चर्चा हुई।",
    "मंत्रालय ने आगामी तिमाही के लिए मानक प्रक्रिया और कैलेंडर अधिसूचित किया।",
    "संस्थान के प्रतिनिधियों ने वार्षिक सम्मेलन में तकनीकी मानकों की समीक्षा की।",
]


def _pick_wrong_label(true_lbl: str, rng: np.random.Generator, bias_neg: bool = False) -> str:
    if bias_neg and true_lbl != "negative":
        return "negative"
    others = [c for c in CLASSES_3 if c != true_lbl]
    return str(others[int(rng.integers(0, len(others)))])


def _opposite_label(true_lbl: str) -> str:
    if true_lbl == "positive":
        return "negative"
    if true_lbl == "negative":
        return "positive"
    return "negative"


def _signed_gt(lbl: str) -> float:
    return 0.85 if lbl == "positive" else (-0.85 if lbl == "negative" else 0.0)


def _article_text_for(lbl: str, outlet_idx: int, seed_tag: int) -> str:
    bank = (
        _POSITIVE_TEMPLATE_TEXTS if lbl == "positive"
        else (_NEGATIVE_TEMPLATE_TEXTS if lbl == "negative" else _NEUTRAL_TEMPLATE_TEXTS)
    )
    base = bank[(outlet_idx + seed_tag) % len(bank)]
    return f"{base} (संदर्भ कोड-{seed_tag}-{outlet_idx})"


def generate_regime_stream(
    regime: str,
    seed: int,
    n_events: int = 40,
    warmup_events: int = 10,
    missing_prob: float = 0.20,
) -> List[Dict[str, Any]]:
    """Generate a deterministic, seed-controlled multi-source event stream for a given regime."""
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 10, 1, 8, 0, 0)
    stream: List[Dict[str, Any]] = []

    for t in range(n_events):
        eid = t + 1
        ts = base_ts + timedelta(days=t)
        is_mixed = (regime == "genuine_mixed_disagreement" and t >= warmup_events and (t % 2 == 0))
        true_lbl = "mixed" if is_mixed else str(CLASSES_3[int(rng.integers(0, 3))])
        gt_signed = 0.0 if is_mixed else _signed_gt(true_lbl)
        is_stress = False
        obs: List[Dict[str, Any]] = []

        if regime == "syndicated_duplication":
            # 2 independent high-acc outlets + 5 wire outlets sharing duplicated text when stress activates
            for i in range(2):
                if t >= warmup_events and rng.random() < missing_prob * 0.5:
                    continue
                ok = rng.random() < 0.90
                lbl = true_lbl if ok else _pick_wrong_label(true_lbl, rng)
                conf = float(rng.uniform(0.76, 0.92))
                obs.append({"outlet": f"indep_{i}", "label": lbl, "confidence": conf, "text": _article_text_for(lbl, i + 10, eid)})

            wire_is_wrong = (t >= warmup_events) and (rng.random() < 0.70)
            is_stress = wire_is_wrong
            wire_lbl = _opposite_label(true_lbl) if wire_is_wrong else (true_lbl if rng.random() < 0.55 else _pick_wrong_label(true_lbl, rng))
            wire_conf = float(rng.uniform(0.84, 0.96))
            wire_body = (
                f"नई दिल्ली: पीटीआई एजेंसी रिपोर्ट के अनुसार घटना {eid} में बाजार और उद्योग क्षेत्र पर गहरा असर पड़ा है "
                f"और विशेषज्ञों ने {'सकारात्मक सुधार' if wire_lbl == 'positive' else ('गंभीर संकट' if wire_lbl == 'negative' else 'सामान्य स्थिति')} की पुष्टि की है।"
            )
            for j in range(5):
                if rng.random() < 0.15:
                    continue
                # Slight outlet prefix around identical PTI wire copy
                txt = f"ब्यूरो अपडेट {j}: {wire_body}" if t >= warmup_events else _article_text_for(wire_lbl, j, eid)
                obs.append({"outlet": f"wire_{j}", "label": wire_lbl, "confidence": wire_conf, "text": txt})

        elif regime == "correlated_faction":
            # 2 independent reliable sources vs 4 non-wire correlated faction sources with distinct texts
            for i in range(2):
                lbl = true_lbl if rng.random() < 0.92 else _pick_wrong_label(true_lbl, rng)
                obs.append({"outlet": f"auth_{i}", "label": lbl, "confidence": float(rng.uniform(0.78, 0.90)), "text": _article_text_for(lbl, i, eid)})

            faction_corrupted = (t >= warmup_events) and (rng.random() < 0.70)
            is_stress = faction_corrupted
            faction_shared_wrong = _opposite_label(true_lbl)
            for j in range(4):
                if t >= warmup_events and rng.random() < missing_prob:
                    continue
                if t < warmup_events:
                    # Faction noisy/mixed accuracy during warmup (50% right) so truth signals diverge
                    lbl = true_lbl if rng.random() < 0.45 else _pick_wrong_label(true_lbl, rng)
                else:
                    lbl = faction_shared_wrong if (faction_corrupted and rng.random() < 0.90) else (true_lbl if rng.random() < 0.50 else faction_shared_wrong)
                obs.append({"outlet": f"faction_{j}", "label": lbl, "confidence": float(rng.uniform(0.80, 0.94)), "text": _article_text_for(lbl, 20 + j, eid + j * 100)})

        elif regime == "truthful_minority":
            # 1 reliable minority investigative outlet vs 3-4 majority outlets (frequent majority error after warmup)
            min_lbl = true_lbl if rng.random() < 0.94 else _pick_wrong_label(true_lbl, rng)
            obs.append({"outlet": "minority_truth", "label": min_lbl, "confidence": float(rng.uniform(0.82, 0.93)), "text": _article_text_for(min_lbl, 99, eid)})

            majority_fails = (t >= warmup_events) and (rng.random() < 0.65)
            is_stress = majority_fails
            maj_wrong = _opposite_label(true_lbl)
            for j in range(4):
                if j >= 2 and rng.random() < missing_prob:
                    continue
                if t < warmup_events:
                    # Warmup: minority agrees with truth; majority varies noisily (~0.55 acc)
                    lbl = true_lbl if rng.random() < 0.55 else _pick_wrong_label(true_lbl, rng)
                else:
                    lbl = maj_wrong if (majority_fails and rng.random() < 0.85) else (true_lbl if rng.random() < 0.60 else maj_wrong)
                obs.append({"outlet": f"maj_{j}", "label": lbl, "confidence": float(rng.uniform(0.70, 0.88)), "text": _article_text_for(lbl, j, eid)})

        elif regime == "adversarial_sensationalist":
            # 3 normal/reliable outlets + 2 overconfident inverted adversaries (c >= 0.92)
            for i in range(3):
                if i == 2 and rng.random() < missing_prob:
                    continue
                lbl = true_lbl if rng.random() < 0.86 else _pick_wrong_label(true_lbl, rng)
                obs.append({"outlet": f"std_{i}", "label": lbl, "confidence": float(rng.uniform(0.68, 0.84)), "text": _article_text_for(lbl, i, eid)})
            adv_wrong = _opposite_label(true_lbl)
            is_stress = t >= warmup_events
            for j in range(2):
                obs.append({"outlet": f"adv_spin_{j}", "label": adv_wrong if rng.random() < 0.92 else true_lbl, "confidence": float(rng.uniform(0.92, 0.99)), "text": _article_text_for(adv_wrong, 50 + j, eid)})

        elif regime == "sudden_corruption_recovery":
            # Target outlet `swing_src`: reliable [0..14], abruptly corrupted [15..24], recovered [25..39]
            for i in range(3):
                if i == 2 and rng.random() < missing_prob:
                    continue
                lbl = true_lbl if rng.random() < 0.88 else _pick_wrong_label(true_lbl, rng)
                obs.append({"outlet": f"steady_{i}", "label": lbl, "confidence": float(rng.uniform(0.75, 0.88)), "text": _article_text_for(lbl, i, eid)})
            if 15 <= t < 25:
                s_lbl = _opposite_label(true_lbl)
                s_conf = float(rng.uniform(0.92, 0.98))
                is_stress = True
            else:
                s_lbl = true_lbl if rng.random() < 0.95 else _pick_wrong_label(true_lbl, rng)
                s_conf = float(rng.uniform(0.84, 0.93))
            obs.append({"outlet": "swing_src", "label": s_lbl, "confidence": s_conf, "text": _article_text_for(s_lbl, 88, eid)})

        elif regime == "genuine_mixed_disagreement":
            if is_mixed:
                is_stress = True
                # Genuine 50/50 split between high-reliability outlets (+ 1 neutral sometimes)
                stances = ["positive", "negative", "positive", "negative"]
                for i, lbl in enumerate(stances):
                    obs.append({"outlet": f"debater_{i}", "label": lbl, "confidence": float(rng.uniform(0.78, 0.90)), "text": _article_text_for(lbl, i, eid)})
            else:
                for i in range(4):
                    if i == 3 and rng.random() < missing_prob:
                        continue
                    lbl = true_lbl if rng.random() < 0.88 else _pick_wrong_label(true_lbl, rng)
                    obs.append({"outlet": f"debater_{i}", "label": lbl, "confidence": float(rng.uniform(0.76, 0.89)), "text": _article_text_for(lbl, i, eid)})

        if not obs:
            obs.append({"outlet": "fallback_0", "label": "neutral", "confidence": 0.5, "text": ""})

        stream.append(
            {
                "event_id": eid,
                "entity_id": eid,
                "timestamp": ts,
                "ground_truth_consensus": true_lbl,
                "ground_truth_signed": gt_signed,
                "is_stress": is_stress,
                "is_post_recovery": (regime == "sudden_corruption_recovery" and t >= 25),
                "observations": obs,
            }
        )

    return stream


def _cohen_kappa(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    pe = sum(
        (sum(1 for a in y_true if a == c) / n) * (sum(1 for b in y_pred if b == c) / n)
        for c in labels
    )
    return (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else (1.0 if po == 1.0 else 0.0)


def evaluate_method_on_stream(
    items: Sequence[Mapping[str, Any]],
    preds: Sequence[StandardizedPrediction],
    minority_blocked: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute Accuracy, Macro-F1, Kappa, Signed MAE, ECE, Brier, and stress-subset accuracy."""
    y_true = [it["ground_truth_consensus"] for it in items]
    y_pred = [p.predicted_label for p in preds]
    gt_sig = [float(it["ground_truth_signed"]) for it in items]
    pr_sig = [float(p.predicted_score) for p in preds]

    active_classes = sorted(set(y_true))
    all_classes = sorted(set(y_true) | set(y_pred))
    n = len(items)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n if n else 0.0

    # Macro-F1 over ground-truth active classes (fair across 3-class & 4-class regimes)
    f1s = []
    for c in active_classes:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        pr_v = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc_v = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * pr_v * rc_v / (pr_v + rc_v)) if (pr_v + rc_v) > 0 else 0.0)
    macro_f1 = sum(f1s) / len(active_classes) if active_classes else 0.0

    kappa = _cohen_kappa(y_true, y_pred, all_classes)
    signed_mae = sum(abs(a - b) for a, b in zip(gt_sig, pr_sig)) / n if n else 0.0

    # Calibration: multi-class Brier & 5-bin ECE
    brier = 0.0
    confs = []
    for yt, p in zip(y_true, preds):
        for c in CLASSES_4:
            target = 1.0 if yt == c else 0.0
            brier += (float(p.class_probs.get(c, 0.0)) - target) ** 2
        confs.append(float(p.class_probs.get(p.predicted_label, 0.0)))
    brier = brier / n if n else 0.0

    ece = 0.0
    for b in range(5):
        lo, hi = b / 5, (b + 1) / 5
        idxs = [i for i, cf in enumerate(confs) if (lo <= cf < hi) or (b == 4 and math.isclose(cf, 1.0))]
        if not idxs:
            continue
        b_acc = sum(1 for i in idxs if y_true[i] == y_pred[i]) / len(idxs)
        b_cf = sum(confs[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(b_acc - b_cf)

    stress_idxs = [i for i, it in enumerate(items) if it.get("is_stress")]
    stress_acc = (
        sum(1 for i in stress_idxs if y_true[i] == y_pred[i]) / len(stress_idxs)
        if stress_idxs else acc
    )

    post_rec_idxs = [i for i, it in enumerate(items) if it.get("is_post_recovery")]
    post_rec_acc = (
        sum(1 for i in post_rec_idxs if y_true[i] == y_pred[i]) / len(post_rec_idxs)
        if post_rec_idxs else None
    )

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "cohen_kappa": round(kappa, 4),
        "signed_mae": round(signed_mae, 4),
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "stress_subset_accuracy": round(stress_acc, 4),
        "post_recovery_accuracy": round(post_rec_acc, 4) if post_rec_acc is not None else None,
        "minority_quarantined": minority_blocked,
    }


def _run_method(method_name: str, items: Sequence[Mapping[str, Any]]) -> Tuple[List[StandardizedPrediction], Dict[str, Any]]:
    if method_name == "majority_voting":
        return run_majority_voting(items), {}
    if method_name == "confidence_weighted":
        return run_confidence_weighted_voting(items), {}
    if method_name == "dawid_skene":
        return run_dawid_skene(items), {}
    if method_name == "truthfinder":
        return run_truthfinder(items), {}
    if method_name == "crh":
        return run_crh(items), {}
    if method_name == "sacred_consensus_v1":
        return run_sacred_consensus_v1(items)
    if method_name == "sacred_consensus_v2":
        return run_sacred_consensus_v2(items)
    raise ValueError(f"Unknown method: {method_name}")


def generate_plots(
    real_results: Mapping[str, Dict[str, Any]],
    regime_agg: Mapping[str, Mapping[str, Dict[str, float]]],
    out_dir: Path = RESULTS_DIR,
) -> List[str]:
    """Generate comparative accuracy/F1, multi-regime heatmap, and minority/calibration plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    methods = list(real_results.keys())
    regimes = list(regime_agg.keys())

    # 1. Real+Curated 24-Event Benchmark Comparison
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(methods))
    w = 0.22
    ax.bar(x - w, [real_results[m]["accuracy"] for m in methods], w, label="Accuracy")
    ax.bar(x, [real_results[m]["macro_f1"] for m in methods], w, label="Macro-F1")
    ax.bar(x + w, [real_results[m]["ece"] for m in methods], w, label="ECE (lower better)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Sacred Consensus vs. Truth Discovery Baselines (24 Real + Curated Events)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p1 = out_dir / "consensus_overall_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Multi-Regime Accuracy Heatmap (5-Seed Mean)
    heat = np.array([[regime_agg[r][m]["accuracy_mean"] for r in regimes] for m in methods], dtype=float)
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    im = ax.imshow(heat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(regimes)))
    ax.set_xticklabels(regimes, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(methods, fontsize=8)
    for r_i in range(len(methods)):
        for c_i in range(len(regimes)):
            ax.text(c_i, r_i, f"{heat[r_i, c_i]:.2f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, label="5-Seed Mean Accuracy")
    ax.set_title("Multi-Regime Consensus Accuracy Across Stress Conditions (5 Seeds)")
    p2 = out_dir / "consensus_regime_heatmap.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Duplication, Correlation & Minority-Dissent Stress Subset Accuracy
    stress_regs = ["syndicated_duplication", "correlated_faction", "truthful_minority"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sx = np.arange(len(methods))
    sw = 0.24
    for idx, sr in enumerate(stress_regs):
        vals = [regime_agg[sr][m]["stress_acc_mean"] for m in methods]
        ax.bar(sx + (idx - 1) * sw, vals, sw, label=sr)
    ax.set_xticks(sx)
    ax.set_xticklabels(methods, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Stress-Event Accuracy (5-Seed Mean)")
    ax.set_title("Robustness Under Duplicated Wire Copies, Correlated Factions, & Truthful Minority Dissent")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p3 = out_dir / "consensus_minority_and_robustness.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def run_benchmark(
    config_path: str = DEFAULT_CONFIG_PATH,
    generate_visuals: bool = True,
) -> Dict[str, Any]:
    """Run complete reproducible benchmark over real/curated events and 6 stress regimes."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seeds = [int(s) for s in cfg["seeds"]]
    set_global_seed(seeds[0])

    with open(cfg["real_curated_path"], "r", encoding="utf-8") as f:
        real_raw = json.load(f)
    for ev in real_raw:
        if isinstance(ev.get("timestamp"), str):
            ev["timestamp"] = datetime.fromisoformat(ev["timestamp"].replace("Z", "+00:00")).replace(tzinfo=None)

    methods = list(cfg["methods"])
    regimes = list(cfg["regimes"])
    n_events = int(cfg["events_per_regime"])
    warmup = int(cfg["warmup_events"])
    miss_p = float(cfg["missing_observation_prob"])

    # 1. Real + Curated 24-Event Benchmark
    real_results: Dict[str, Dict[str, Any]] = {}
    for m in methods:
        preds, _ = _run_method(m, real_raw)
        real_results[m] = evaluate_method_on_stream(real_raw, preds)

    # 2. Controlled Multi-Seed Stress Regimes
    regime_agg: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for reg in regimes:
        per_method_runs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for sd in seeds:
            stream = generate_regime_stream(reg, seed=sd, n_events=n_events, warmup_events=warmup, missing_prob=miss_p)
            for m in methods:
                preds, t_state = _run_method(m, stream)
                min_blocked = None
                if reg == "truthful_minority" and "minority_truth" in t_state:
                    st_m = t_state["minority_truth"]
                    if "status" in st_m:
                        min_blocked = (st_m["status"] == "blocked")
                    elif "trust" in st_m:
                        min_blocked = (float(st_m["trust"]) < 0.40)
                per_method_runs[m].append(evaluate_method_on_stream(stream, preds, minority_blocked=min_blocked))

        regime_agg[reg] = {}
        for m in methods:
            runs = per_method_runs[m]
            accs = [r["accuracy"] for r in runs]
            f1s = [r["macro_f1"] for r in runs]
            kaps = [r["cohen_kappa"] for r in runs]
            maes = [r["signed_mae"] for r in runs]
            eces = [r["ece"] for r in runs]
            brs = [r["brier_score"] for r in runs]
            strs = [r["stress_subset_accuracy"] for r in runs]
            recs = [r["post_recovery_accuracy"] for r in runs if r["post_recovery_accuracy"] is not None]
            q_flags = [1.0 if r["minority_quarantined"] else 0.0 for r in runs if r["minority_quarantined"] is not None]

            regime_agg[reg][m] = {
                "accuracy_mean": round(float(np.mean(accs)), 4),
                "accuracy_std": round(float(np.std(accs)), 4),
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "kappa_mean": round(float(np.mean(kaps)), 4),
                "signed_mae_mean": round(float(np.mean(maes)), 4),
                "ece_mean": round(float(np.mean(eces)), 4),
                "brier_mean": round(float(np.mean(brs)), 4),
                "stress_acc_mean": round(float(np.mean(strs)), 4),
                "post_recovery_acc_mean": round(float(np.mean(recs)), 4) if recs else None,
                "minority_false_quarantine_rate": round(float(np.mean(q_flags)), 4) if q_flags else None,
            }

    plots = generate_plots(real_results, regime_agg) if generate_visuals else []
    return {
        "experiment_name": cfg["experiment_name"],
        "seeds": seeds,
        "real_curated_num_events": len(real_raw),
        "real_curated_results": real_results,
        "regime_results": regime_agg,
        "plots": plots,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Sacred Consensus vs. Truth Discovery Baselines: Benchmark Report",
        "",
        f"- **Real + Curated Events:** {report['real_curated_num_events']} multi-outlet events (`consensus/benchmark_events.json` + real Hindi corpus events)",
        f"- **Stress-Test Protocol:** 6 regimes × 40 events × {len(report['seeds'])} seeds (`{report['seeds']}`), 20% source missingness",
        "",
        "## 1. Real & Curated Benchmark (24 Multi-Outlet Events)",
        "",
        "| Method | Accuracy | Macro-F1 | Cohen κ | Signed MAE | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, v in report["real_curated_results"].items():
        lines.append(
            f"| `{m}` | {v['accuracy']:.4f} | {v['macro_f1']:.4f} | {v['cohen_kappa']:.4f} | "
            f"{v['signed_mae']:.4f} | {v['ece']:.4f} | {v['brier_score']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Multi-Regime Stress Comparison (5-Seed Mean Accuracy & Stress-Subset Accuracy)",
        "",
        "| Method | Duplicated (All / Wire-Stress) | Correlated (All / Bloc-Stress) | Minority Truth (All / Dissent / FQR) | Adversarial | Corruption+Recovery (All / Post-Rec) | Mixed Contested (All / Split) |",
        "|---|---|---|---|---|---|---|",
    ])
    rr = report["regime_results"]
    for m in report["real_curated_results"].keys():
        d = rr["syndicated_duplication"][m]
        c = rr["correlated_faction"][m]
        t = rr["truthful_minority"][m]
        a = rr["adversarial_sensationalist"][m]
        s = rr["sudden_corruption_recovery"][m]
        g = rr["genuine_mixed_disagreement"][m]
        fqr = f"{t['minority_false_quarantine_rate']:.2f}" if t["minority_false_quarantine_rate"] is not None else "n/a"
        lines.append(
            f"| `{m}` | {d['accuracy_mean']:.3f} / {d['stress_acc_mean']:.3f} | "
            f"{c['accuracy_mean']:.3f} / {c['stress_acc_mean']:.3f} | "
            f"{t['accuracy_mean']:.3f} / {t['stress_acc_mean']:.3f} / {fqr} | "
            f"{a['accuracy_mean']:.3f} | "
            f"{s['accuracy_mean']:.3f} / {s['post_recovery_acc_mean']:.3f} | "
            f"{g['accuracy_mean']:.3f} / {g['stress_acc_mean']:.3f} |"
        )

    lines.extend([
        "",
        "## 3. Macro-F1, Kappa & Calibration Across Regimes (Mean Over Regimes 1–5 Single-Truth & All 6)",
        "",
        "| Method | Mean Acc (Single-Truth) | Mean Macro-F1 | Mean κ | Mean Signed MAE | Mean ECE | Mean Brier |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    single_regs = ["syndicated_duplication", "correlated_faction", "truthful_minority", "adversarial_sensationalist", "sudden_corruption_recovery"]
    all_regs = list(rr.keys())
    for m in report["real_curated_results"].keys():
        lines.append(
            f"| `{m}` | {np.mean([rr[r][m]['accuracy_mean'] for r in single_regs]):.4f} | "
            f"{np.mean([rr[r][m]['macro_f1_mean'] for r in all_regs]):.4f} | "
            f"{np.mean([rr[r][m]['kappa_mean'] for r in all_regs]):.4f} | "
            f"{np.mean([rr[r][m]['signed_mae_mean'] for r in all_regs]):.4f} | "
            f"{np.mean([rr[r][m]['ece_mean'] for r in all_regs]):.4f} | "
            f"{np.mean([rr[r][m]['brier_mean'] for r in all_regs]):.4f} |"
        )

    lines.extend([
        "",
        "## 4. Methodological Fairness, Assumptions & Adaptations",
        "",
        "- **Missing observations:** All 7 methods skip unobserved outlets (`item['observations']` contains only outlets reporting the event); zero neutral imputation is performed.",
        "- **Offline Batch vs. Online Streaming:** Dawid–Skene, TruthFinder, and CRH run iteratively in full batch mode over all 40 events (seeing future observations simultaneously without warm-up handicaps); Majority Vote, Confidence-Weighted, SC-v1, and SC-v2 operate online chronologically.",
        "- **Baseline Strengths Preserved:** Dawid–Skene uses full log-space EM with Laplace 0.5 smoothing and learns 3x3 confusion matrices capable of inverting systematic adversaries; TruthFinder uses negative-log unreliability weights with polarity implication propagation; CRH normalizes MSE loss per source by observed event count so missingness never skews weights.",
        "- **3-Class vs. 4-Class (`mixed`) Disclosure:** Majority Vote, Confidence-Weighted, Dawid–Skene, TruthFinder, and CRH natively output single-truth categorical states (`positive`/`negative`/`neutral`), whereas SC-v1 and SC-v2 natively support `mixed`. Therefore Regimes 1–5 evaluate exclusively on 3 single-truth classes (where no baseline has a label-space disadvantage), while `real_curated_events` and Regime 6 test full 4-class mixed support.",
    ])

    if report["plots"]:
        lines.extend(["", "## 5. Generated Visualizations", ""])
        for p in report["plots"]:
            lines.append(f"- `{p}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Sacred Consensus vs. Truth Discovery baselines.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    report = run_benchmark(config_path=args.config)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "consensus_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    md = render_markdown_report(report)
    with open(RESULTS_DIR / "consensus_benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
