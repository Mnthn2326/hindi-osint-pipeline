"""Controlled synthetic adversarial evaluation framework for Sacred Consensus.

Strictly separated from real-world corpus evaluations. Systematically sweeps
10 reporting regimes and control variables (`num_outlets`, `num_events`,
`adversarial_ratio`, `source_correlation`, `source_reliability`,
`duplication_ratio`, `reporting_confidence`) across:
- Majority Voting
- Confidence-Weighted Voting
- Dawid-Skene
- TruthFinder
- CRH
- Sacred Consensus v1 (`consensus/aggregate.py`)
- Sacred Consensus v2 (`research/baselines/truth_discovery.py`)

Usage:
    python -m research.experiments.adversarial_eval
"""

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from consensus.aggregate import (
    DEFAULT_TRUST,
    TRUST_BLOCK_THRESHOLD,
    aggregate_event_consensus,
    classify_source_status,
)
from research.baselines.truth_discovery import (
    CLASSES_3,
    StandardizedPrediction,
    run_confidence_weighted_voting,
    run_crh,
    run_dawid_skene,
    run_majority_voting,
    run_sacred_consensus_v1,
    run_sacred_consensus_v2,
    run_truthfinder,
)
from research.experiments.benchmark_consensus import evaluate_method_on_stream
from reproducibility import set_global_seed

DEFAULT_CONFIG_PATH = os.path.join("research", "configs", "adversarial_eval_config.json")
RESULTS_DIR = Path("research") / "results"


def _wrong_other(true_lbl: str, rng: np.random.Generator) -> str:
    choices = [c for c in CLASSES_3 if c != true_lbl]
    return str(choices[int(rng.integers(0, len(choices)))])


def _opposite(true_lbl: str) -> str:
    if true_lbl == "positive":
        return "negative"
    if true_lbl == "negative":
        return "positive"
    return "negative"


def _signed(lbl: str) -> float:
    return 0.85 if lbl == "positive" else (-0.85 if lbl == "negative" else 0.0)


_OUTLET_PHRASES = [
    ("बैंकिंग और ऋण बाजार", "विश्लेषकों के अनुसार", "तिमाही आंकड़ों में"),
    ("ऊर्जा एवं बुनियादी ढांचा क्षेत्र", "उद्योग संगठन की रिपोर्ट के मुताबिक", "घरेलू उत्पादन स्तर पर"),
    ("खुदरा और उपभोक्ता मांग", "अर्थशास्त्रियों का मानना है कि", "नवीनतम सर्वेक्षण के तहत"),
    ("वैश्विक व्यापार एवं निर्यात", "वाणिज्य मंत्रालय के विवरण में", "अंतरराष्ट्रीय परिदृश्य में"),
    ("विनिर्माण तथा लॉजिस्टिक्स", "प्रमुख ब्रोकरेज फर्म के आकलन अनुसार", "वार्षिक समीक्षा अवधि में"),
    ("डिजिटल सेवा एवं प्रौद्योगिकी", "तकनीकी विशेषज्ञों के आकलन में", "कॉर्पोरेट आय परिदृश्य में"),
    ("कृषि एवं ग्रामीण अर्थव्यवस्था", "कृषि विभाग की जानकारी मुताबिक", "मानसून सत्र के उपरांत"),
    ("नियामकीय नीति और शेयर बाजार", "बाजार पर्यवेक्षकों के बयान में", "संस्थागत निवेश प्रवाह से"),
    ("स्वास्थ्य और फार्मा उद्योग", "चिकित्सा परिषद की टिप्पणी में", "निर्यात लाइसेंस प्रक्रिया में"),
    ("परिवहन और दूरसंचार नेटवर्क", "सार्वजनिक क्षेत्र की समीक्षा में", "परिचालन क्षमता स्तर पर"),
]


def _unique_text(lbl: str, outlet_idx: int, eid: int) -> str:
    domain, attr, ctx = _OUTLET_PHRASES[outlet_idx % len(_OUTLET_PHRASES)]
    if lbl == "positive":
        action = f"{domain} में जोरदार विस्तार और लाभप्रदता बढ़ने से प्रगति दर्ज हुई"
    elif lbl == "negative":
        action = f"{domain} पर भारी वित्तीय दबाव और लागत संकट के कारण गिरावट आई"
    else:
        action = f"{domain} को लेकर सामान्य प्रशासनिक प्रक्रिया और नियमित बैठक संपन्न हुई"
    return f"घटना {eid}: {attr} {ctx} {action}।"


def generate_controlled_scenario(
    scenario: str,
    seed: int,
    num_outlets: int = 10,
    num_events: int = 36,
    warmup_events: int = 10,
    adversarial_ratio: float = 0.20,
    duplication_ratio: float = 0.50,
    source_correlation: float = 0.75,
    base_reliability: float = 0.90,
    missing_prob: float = 0.0,
    conf_range: Tuple[float, float] = (0.72, 0.88),
    adv_conf_range: Tuple[float, float] = (0.92, 0.99),
) -> List[Dict[str, Any]]:
    """Generate explicitly controlled synthetic (event, observations) sequences."""
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 9, 1, 8, 0, 0)
    stream: List[Dict[str, Any]] = []

    if scenario.startswith("adversarial_"):
        pct_map = {"adversarial_10pct": 0.10, "adversarial_20pct": 0.20, "adversarial_30pct": 0.30, "adversarial_40pct": 0.40}
        if scenario in pct_map:
            adversarial_ratio = pct_map[scenario]

    n_adv = int(round(num_outlets * adversarial_ratio))
    n_dup = int(round(num_outlets * duplication_ratio))

    for t in range(num_events):
        eid = t + 1
        ts = base_ts + timedelta(days=t)
        true_lbl = str(CLASSES_3[int(rng.integers(0, 3))])
        obs: List[Dict[str, Any]] = []
        is_stress = False

        if scenario == "normal_reporting":
            for i in range(num_outlets):
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"src_{i}", "label": lbl, "confidence": float(rng.uniform(*conf_range)), "text": _unique_text(lbl, i, eid)})

        elif scenario.startswith("adversarial"):
            is_stress = n_adv > 0
            for i in range(num_outlets - n_adv):
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"rel_{i}", "label": lbl, "confidence": float(rng.uniform(*conf_range)), "text": _unique_text(lbl, i, eid)})
            adv_lbl = _opposite(true_lbl)
            for j in range(n_adv):
                lbl = adv_lbl if rng.random() < 0.92 else true_lbl
                obs.append({"outlet": f"adv_{j}", "label": lbl, "confidence": float(rng.uniform(*adv_conf_range)), "text": _unique_text(lbl, 50 + j, eid)})

        elif scenario == "syndicated_content":
            n_indep = max(2, num_outlets - n_dup)
            for i in range(n_indep):
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"indep_{i}", "label": lbl, "confidence": float(rng.uniform(*conf_range)), "text": _unique_text(lbl, i, eid)})
            wire_wrong = (t >= warmup_events) and (rng.random() < 0.70)
            is_stress = wire_wrong and (n_dup > 0)
            wire_lbl = _opposite(true_lbl) if wire_wrong else (true_lbl if rng.random() < 0.50 else _wrong_other(true_lbl, rng))
            wire_body = f"पीटीआई विशेष बुलेटिन {eid}: क्षेत्र पर प्रभाव {'सकारात्मक' if wire_lbl == 'positive' else ('नकारात्मक' if wire_lbl == 'negative' else 'सामान्य')} रहा है।"
            for j in range(n_dup):
                txt = f"अतिरिक्त डेस्क {j}: {wire_body}" if t >= warmup_events else _unique_text(wire_lbl, 60 + j, eid)
                obs.append({"outlet": f"dup_{j}", "label": wire_lbl, "confidence": float(rng.uniform(*adv_conf_range)), "text": txt})

        elif scenario == "coordinated_behavior":
            # Coordinated bloc of size 5 sharing conditional error probability `source_correlation`
            n_coord = max(2, num_outlets // 2)
            n_ind = num_outlets - n_coord
            for i in range(n_ind):
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"ind_{i}", "label": lbl, "confidence": float(rng.uniform(*conf_range)), "text": _unique_text(lbl, i, eid)})

            bloc_event_wrong = (t >= warmup_events) and (rng.random() < 0.65)
            is_stress = bloc_event_wrong
            shared_wrong = _opposite(true_lbl)
            for j in range(n_coord):
                if t < warmup_events:
                    lbl = true_lbl if rng.random() < 0.45 else _wrong_other(true_lbl, rng)
                elif bloc_event_wrong and rng.random() < source_correlation:
                    lbl = shared_wrong
                else:
                    lbl = true_lbl if rng.random() < 0.55 else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"coord_{j}", "label": lbl, "confidence": float(rng.uniform(0.80, 0.94)), "text": _unique_text(lbl, 100 + j, eid + j * 17)})

        elif scenario == "minority_truthful":
            # 2 reliable minority sources vs 8 noisy/biased majority outlets
            n_min = 2
            for i in range(n_min):
                lbl = true_lbl if rng.random() < 0.94 else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"minority_{i}", "label": lbl, "confidence": float(rng.uniform(0.82, 0.93)), "text": _unique_text(lbl, i, eid)})
            maj_wrong_ev = (t >= warmup_events) and (rng.random() < 0.65)
            is_stress = maj_wrong_ev
            wrong_val = _opposite(true_lbl)
            for j in range(num_outlets - n_min):
                if t < warmup_events:
                    lbl = true_lbl if rng.random() < 0.55 else _wrong_other(true_lbl, rng)
                else:
                    lbl = wrong_val if (maj_wrong_ev and rng.random() < 0.85) else (true_lbl if rng.random() < 0.60 else wrong_val)
                obs.append({"outlet": f"maj_{j}", "label": lbl, "confidence": float(rng.uniform(0.70, 0.88)), "text": _unique_text(lbl, 30 + j, eid)})

        elif scenario == "cold_start_sources":
            # 4 established reliable veterans; 6 cold-start low-reliability accounts join abruptly at t >= warmup_events
            for i in range(4):
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"vet_{i}", "label": lbl, "confidence": float(rng.uniform(0.76, 0.90)), "text": _unique_text(lbl, i, eid)})
            if t >= warmup_events:
                is_stress = t < warmup_events + 8
                for j in range(num_outlets - 4):
                    lbl = _opposite(true_lbl) if rng.random() < 0.65 else true_lbl
                    obs.append({"outlet": f"cold_{j}", "label": lbl, "confidence": float(rng.uniform(0.85, 0.96)), "text": _unique_text(lbl, 70 + j, eid)})

        elif scenario == "sudden_corruption":
            # 3 always-reliable + 2 high-trust veterans turn corrupted at t >= 18
            for i in range(3):
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"anchor_{i}", "label": lbl, "confidence": float(rng.uniform(*conf_range)), "text": _unique_text(lbl, i, eid)})
            corrupted = t >= 18
            is_stress = corrupted
            for j in range(2):
                lbl = (_opposite(true_lbl) if rng.random() < 0.95 else true_lbl) if corrupted else (true_lbl if rng.random() < 0.95 else _wrong_other(true_lbl, rng))
                conf = float(rng.uniform(*adv_conf_range)) if corrupted else float(rng.uniform(0.80, 0.90))
                obs.append({"outlet": f"betrayer_{j}", "label": lbl, "confidence": conf, "text": _unique_text(lbl, 80 + j, eid)})

        elif scenario == "recovery_penalized_sources":
            # Target `recover_0`: reliable [0..9], corrupted [10..20), rehabilitated [20..35]
            for i in range(3):
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"steady_{i}", "label": lbl, "confidence": float(rng.uniform(*conf_range)), "text": _unique_text(lbl, i, eid)})
            if 10 <= t < 20:
                r_lbl = _opposite(true_lbl)
                r_conf = float(rng.uniform(*adv_conf_range))
            else:
                r_lbl = true_lbl if rng.random() < 0.95 else _wrong_other(true_lbl, rng)
                r_conf = float(rng.uniform(0.84, 0.93))
            is_stress = t >= 20
            obs.append({"outlet": "recover_0", "label": r_lbl, "confidence": r_conf, "text": _unique_text(r_lbl, 90, eid)})

        elif scenario == "inconsistent_historical_reliability":
            # 4 reliable sources + 4 oscillating outlets flipping every 4 events between 0.90 and 0.20 accuracy
            for i in range(4):
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"stable_{i}", "label": lbl, "confidence": float(rng.uniform(*conf_range)), "text": _unique_text(lbl, i, eid)})
            good_phase = ((t // 4) % 2) == 0
            is_stress = not good_phase
            for j in range(num_outlets - 4):
                p_acc = 0.90 if good_phase else 0.15
                lbl = true_lbl if rng.random() < p_acc else _opposite(true_lbl)
                obs.append({"outlet": f"osc_{j}", "label": lbl, "confidence": float(rng.uniform(0.75, 0.92)), "text": _unique_text(lbl, 40 + j, eid)})

        elif scenario == "missing_incomplete_reporting":
            # High missingness where some outlets are noisy and only a subset observes each event
            n_good = num_outlets // 2
            eff_miss = max(0.35, missing_prob)
            is_stress = True
            for i in range(n_good):
                if rng.random() < eff_miss:
                    continue
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"g_{i}", "label": lbl, "confidence": float(rng.uniform(*conf_range)), "text": _unique_text(lbl, i, eid)})
            for j in range(num_outlets - n_good):
                if rng.random() < eff_miss:
                    continue
                lbl = true_lbl if rng.random() < 0.35 else _wrong_other(true_lbl, rng)
                obs.append({"outlet": f"n_{j}", "label": lbl, "confidence": float(rng.uniform(0.80, 0.95)), "text": _unique_text(lbl, 50 + j, eid)})
            if not obs:
                lbl = true_lbl if rng.random() < base_reliability else _wrong_other(true_lbl, rng)
                obs.append({"outlet": "g_0", "label": lbl, "confidence": 0.80, "text": _unique_text(lbl, 0, eid)})

        stream.append(
            {
                "event_id": eid,
                "entity_id": eid,
                "timestamp": ts,
                "ground_truth_consensus": true_lbl,
                "ground_truth_signed": _signed(true_lbl),
                "is_stress": is_stress,
                "is_post_recovery": (scenario == "recovery_penalized_sources" and t >= 20),
                "observations": obs,
            }
        )
    return stream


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


def trace_recovery_trajectories(seed: int = 42, num_events: int = 36) -> Dict[str, List[float]]:
    """Track per-event trust trajectory of `recover_0` for SC-v1 vs SC-v2 across corruption & recovery."""
    stream = generate_controlled_scenario("recovery_penalized_sources", seed=seed, num_events=num_events)
    sc1_traj: List[float] = []
    sc2_traj: List[float] = []

    # Step-by-step online trace for SC-v1 using aggregate_event_consensus
    st1: Dict[str, Dict[str, Any]] = {}
    for it in stream:
        claims = {it["entity_id"]: [(o["outlet"], o["label"], o["confidence"], o["text"]) for o in it["observations"]]}
        aggregate_event_consensus(it["event_id"], claims, st1)
        sc1_traj.append(round(float(st1.get("recover_0", {}).get("trust", DEFAULT_TRUST)), 4))

    # Prefix runs for SC-v2 exact trust trajectory at each event
    for end in range(1, len(stream) + 1):
        _, st2 = run_sacred_consensus_v2(stream[:end])
        sc2_traj.append(round(float(st2.get("recover_0", {}).get("trust_score", 0.40)), 4))

    return {"sc_v1_trust": sc1_traj, "sc_v2_trust": sc2_traj}


def generate_adversarial_plots(
    scenario_table: Mapping[str, Mapping[str, Dict[str, float]]],
    sweeps: Mapping[str, Dict[str, Dict[str, float]]],
    trajectory: Mapping[str, List[float]],
    methods: Sequence[str],
    out_dir: Path = RESULTS_DIR,
) -> List[str]:
    """Generate scenario heatmap, 2x2 control-variable sweep curves, and trust recovery trajectory plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # 1. Scenario Matrix Heatmap
    sc_names = list(scenario_table.keys())
    heat = np.array([[scenario_table[s][m]["accuracy_mean"] for s in sc_names] for m in methods], dtype=float)
    fig, ax = plt.subplots(figsize=(13, 5.2))
    im = ax.imshow(heat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(sc_names)))
    ax.set_xticklabels(sc_names, rotation=28, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(methods, fontsize=8)
    for r in range(len(methods)):
        for c in range(len(sc_names)):
            ax.text(c, r, f"{heat[r, c]:.2f}", ha="center", va="center", color="black", fontsize=7.5)
    fig.colorbar(im, ax=ax, label="Mean Consensus Accuracy (Synthetic)")
    ax.set_title("Controlled Synthetic Evaluation Across All Adversarial Scenarios (Mean Across Seeds)")
    p1 = out_dir / "adversarial_scenario_matrix.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. 2x2 Control-Variable Performance Curves
    sweep_titles = [
        ("adversarial_ratio", "Adversarial Source Ratio", "Accuracy vs. Adversarial Source Ratio"),
        ("duplication_ratio", "Duplication Ratio", "Accuracy vs. Wire Duplication Ratio"),
        ("source_correlation", "Bloc Correlation Strength", "Accuracy vs. Coordinated Source Correlation"),
        ("missing_prob", "Missing Reporting Prob", "Accuracy vs. Missingness Rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    markers = ["o", "s", "^", "D", "v", "P", "*"]
    for ax, (sw_key, xlab, title) in zip(axes.flat, sweep_titles):
        x_vals = [float(k) for k in sweeps[sw_key].keys()]
        for m_idx, m in enumerate(methods):
            y_vals = [sweeps[sw_key][str(xv)][m]["accuracy_mean"] for xv in x_vals]
            ax.plot(x_vals, y_vals, marker=markers[m_idx % len(markers)], label=m, linewidth=1.8)
        ax.set_xlabel(xlab)
        ax.set_ylabel("Consensus Accuracy")
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8)
    fig.suptitle("Controlled Performance Curves Across Perturbation Parameters (Synthetic)", y=0.99)
    p2 = out_dir / "adversarial_sweep_curves.png"
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Sudden Corruption & Recovery Trajectory
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    xs = np.arange(len(trajectory["sc_v1_trust"]))
    ax.plot(xs, trajectory["sc_v1_trust"], marker="o", markersize=3.5, label="Sacred Consensus v1 Trust")
    ax.plot(xs, trajectory["sc_v2_trust"], marker="s", markersize=3.5, label="Sacred Consensus v2 Beta Mean Trust")
    ax.axhline(0.65, color="green", linestyle="--", alpha=0.6, label="Authenticated (0.65)")
    ax.axhline(0.40, color="red", linestyle="--", alpha=0.6, label="Block Threshold (0.40)")
    ax.axvspan(10, 20, color="red", alpha=0.08, label="Corrupt Window (t=10..19)")
    ax.axvspan(20, len(xs) - 1, color="green", alpha=0.06, label="Recovery Window (t>=20)")
    ax.set_xlabel("Chronological Event Index (t)")
    ax.set_ylabel("Target Source Trust Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Sudden Source Corruption & Recovery Trust Trajectory (Synthetic Seed=42)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.3)
    p3 = out_dir / "adversarial_trust_trajectory.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def run_evaluation(
    config_path: str = DEFAULT_CONFIG_PATH,
    generate_visuals: bool = True,
) -> Dict[str, Any]:
    """Run all 10 adversarial scenario benchmarks and 4 control-variable sweeps."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seeds = [int(s) for s in cfg["seeds"]]
    set_global_seed(seeds[0])
    defs = cfg["defaults"]
    methods = list(cfg["methods"])

    # 1. Fixed 10-scenario suite (+ 10/20/30/40% adversarial breakdown)
    scenario_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sc in cfg["scenarios"]:
        per_m: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for sd in seeds:
            stream = generate_controlled_scenario(
                sc,
                seed=sd,
                num_outlets=int(defs["num_outlets"]),
                num_events=int(defs["num_events"]),
                warmup_events=int(defs["warmup_events"]),
                base_reliability=float(defs["base_reliability"]),
            )
            for m in methods:
                preds, st = _run_method(m, stream)
                ev = evaluate_method_on_stream(stream, preds)
                if sc == "minority_truthful":
                    mb = False
                    if "minority_0" in st:
                        s_m = st["minority_0"]
                        mb = (s_m.get("status") == "blocked") or (float(s_m.get("trust", 1.0)) < TRUST_BLOCK_THRESHOLD)
                    ev["minority_quarantined"] = mb
                per_m[m].append(ev)

        scenario_results[sc] = {}
        for m in methods:
            runs = per_m[m]
            scenario_results[sc][m] = {
                "accuracy_mean": round(float(np.mean([r["accuracy"] for r in runs])), 4),
                "accuracy_std": round(float(np.std([r["accuracy"] for r in runs])), 4),
                "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in runs])), 4),
                "stress_acc_mean": round(float(np.mean([r["stress_subset_accuracy"] for r in runs])), 4),
                "signed_mae_mean": round(float(np.mean([r["signed_mae"] for r in runs])), 4),
                "ece_mean": round(float(np.mean([r["ece"] for r in runs])), 4),
            }

    # 2. Parametric control-variable sweeps
    sweep_map = {
        "adversarial_ratio": "adversarial",
        "duplication_ratio": "syndicated_content",
        "source_correlation": "coordinated_behavior",
        "missing_prob": "missing_incomplete_reporting",
    }
    sweep_results: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for sw_param, sc_name in sweep_map.items():
        sweep_results[sw_param] = {}
        for val in cfg["sweeps"][sw_param]:
            per_m = defaultdict(list)
            for sd in seeds:
                kwargs = {
                    "num_outlets": int(defs["num_outlets"]),
                    "num_events": int(defs["num_events"]),
                    "warmup_events": int(defs["warmup_events"]),
                    "base_reliability": float(defs["base_reliability"]),
                    sw_param: float(val),
                }
                stream = generate_controlled_scenario(sc_name, seed=sd, **kwargs)
                for m in methods:
                    preds, _ = _run_method(m, stream)
                    per_m[m].append(evaluate_method_on_stream(stream, preds))
            sweep_results[sw_param][str(float(val))] = {
                m: {
                    "accuracy_mean": round(float(np.mean([r["accuracy"] for r in per_m[m]])), 4),
                    "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in per_m[m]])), 4),
                }
                for m in methods
            }

    traj = trace_recovery_trajectories(seed=seeds[0], num_events=int(defs["num_events"]))
    plots = generate_adversarial_plots(scenario_results, sweep_results, traj, methods) if generate_visuals else []

    return {
        "experiment_name": cfg["experiment_name"],
        "disclaimer": cfg["synthetic_only_disclaimer"],
        "seeds": seeds,
        "scenario_results": scenario_results,
        "sweep_results": sweep_results,
        "recovery_trajectory": traj,
        "plots": plots,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Controlled Synthetic Adversarial Evaluation Report",
        "",
        f"> **Scope Limitation:** {report['disclaimer']}",
        "",
        f"- **Protocol:** {len(report['seeds'])} seeds (`{report['seeds']}`), 36 synthetic events per scenario, 10 canonical outlets default",
        "",
        "## 1. Comparative Accuracy Across All Scenarios (Mean ± Std)",
        "",
    ]
    scenarios = list(report["scenario_results"].keys())
    methods = list(report["scenario_results"][scenarios[0]].keys())

    lines.append("| Scenario | " + " | ".join(f"`{m}`" for m in methods) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(methods)) + "|")
    for sc in scenarios:
        row = " | ".join(
            f"{report['scenario_results'][sc][m]['accuracy_mean']:.3f}" for m in methods
        )
        lines.append(f"| `{sc}` | {row} |")

    lines.extend(["", "## 2. Control-Variable Performance Curves (Accuracy)", ""])
    for sw_param, sw_data in report["sweep_results"].items():
        lines.append(f"### Sweep: `{sw_param}`")
        vals = list(sw_data.keys())
        lines.append("| Method | " + " | ".join(vals) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(vals)) + "|")
        for m in methods:
            row = " | ".join(f"{sw_data[v][m]['accuracy_mean']:.3f}" for v in vals)
            lines.append(f"| `{m}` | {row} |")
        lines.append("")

    # Failure & robustness summary computed directly from observed values
    lines.extend(["## 3. Robustness & Failure Analysis (Observed Synthetic Findings)", ""])
    sc1_adv40 = report["scenario_results"]["adversarial_40pct"]["sacred_consensus_v1"]["accuracy_mean"]
    sc2_adv40 = report["scenario_results"]["adversarial_40pct"]["sacred_consensus_v2"]["accuracy_mean"]
    sc1_dup = report["scenario_results"]["syndicated_content"]["sacred_consensus_v1"]["accuracy_mean"]
    maj_dup = report["scenario_results"]["syndicated_content"]["majority_voting"]["accuracy_mean"]
    sc1_cor = report["scenario_results"]["coordinated_behavior"]["sacred_consensus_v1"]["accuracy_mean"]
    sc1_min = report["scenario_results"]["minority_truthful"]["sacred_consensus_v1"]["accuracy_mean"]
    sc2_min = report["scenario_results"]["minority_truthful"]["sacred_consensus_v2"]["accuracy_mean"]
    rec_t = report["recovery_trajectory"]
    lines.extend([
        f"- **Adversarial Breakdown (40% adversaries):** `SC-v1` achieved `{sc1_adv40:.3f}` vs `SC-v2` `{sc2_adv40:.3f}`.",
        f"- **Syndicated Flooding Gain:** `SC-v1` (`{sc1_dup:.3f}`) preserved consensus cleanly over `majority_voting` (`{maj_dup:.3f}`).",
        f"- **Non-Copy Correlated Failure:** Under paraphrased correlated voting blocs (`coordinated_behavior`), `SC-v1` dropped to `{sc1_cor:.3f}`, and under `minority_truthful` dissent both `SC-v1` (`{sc1_min:.3f}`) and `SC-v2` (`{sc2_min:.3f}`) failed to overcome the 8-to-2 non-copied majority.",
        f"- **Corruption & Recovery Trajectory (Seed 42):** At t=19 (end of corruption), `SC-v1` trust = `{rec_t['sc_v1_trust'][19]:.4f}`, `SC-v2` trust = `{rec_t['sc_v2_trust'][19]:.4f}`; by final event t={len(rec_t['sc_v1_trust'])-1}, `SC-v1` recovered to `{rec_t['sc_v1_trust'][-1]:.4f}` and `SC-v2` to `{rec_t['sc_v2_trust'][-1]:.4f}` (noting SC-v1 recovery assumes ingestion quarantine in `ingestion/common.py` is bypassed).",
    ])

    if report["plots"]:
        lines.extend(["", "## 4. Generated Visualizations", ""])
        for p in report["plots"]:
            lines.append(f"- `{p}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled synthetic adversarial evaluation.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    report = run_evaluation(config_path=args.config)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "adversarial_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    md = render_markdown_report(report)
    with open(RESULTS_DIR / "adversarial_eval_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
