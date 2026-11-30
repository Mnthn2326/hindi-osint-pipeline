"""Offline ablation & validation benchmark for Sacred Consensus & Source Quarantine.

Compares:
- Baseline: Unweighted majority-vote consensus across all sources.
- Proposed: Trust-weighted Sacred Consensus with EMA source trust updates
  and automatic quarantine of persistent outlier sources.

Usage:
    python -m consensus.evaluate_ablation
    python -m consensus.evaluate_ablation --input consensus/benchmark_events.json
"""

import argparse
import json
import os
from typing import Any, Dict, List, Sequence

from consensus.aggregate import (
    DEFAULT_TRUST,
    TRUST_BLOCK_THRESHOLD,
    classify_source_status,
    compute_branch_deviation,
    compute_consensus,
    compute_sacred_consensus,
    is_outlier_branch,
    signed_impact,
    update_source_trust,
)


def compute_macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Compute unweighted Macro-F1 across all classes present in y_true/y_pred."""
    classes = sorted(set(y_true) | set(y_pred))
    if not classes or not y_true:
        return 0.0

    f1_scores: List[float] = []
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)

    return sum(f1_scores) / len(f1_scores)


def run_ablation(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run chronological baseline vs. Sacred Consensus ablation on benchmark events."""
    y_true: List[str] = []
    y_base: List[str] = []
    y_sacred: List[str] = []

    raw_errors: List[float] = []
    sacred_errors: List[float] = []

    trust_state: Dict[str, Dict[str, Any]] = {}

    for ev in events:
        gt_label = ev["ground_truth_consensus"]
        gt_signed = float(ev.get("ground_truth_signed", 0.0))
        sources = ev["sources"]

        outlets = [s["outlet"] for s in sources]
        labels = [s["label"] for s in sources]
        confs = [float(s["confidence"]) for s in sources]

        # Baseline: unweighted majority vote & mean signed score
        base_label = compute_consensus(labels, confs)
        raw_signed = sum(signed_impact(l, c) for l, c in zip(labels, confs)) / len(labels)

        # Proposed: trust-weighted Sacred Consensus
        weights: List[float] = []
        for outlet in outlets:
            if outlet not in trust_state:
                trust_state[outlet] = {"trust": DEFAULT_TRUST, "claims": 0, "drifts": 0}
            t = float(trust_state[outlet]["trust"])
            weights.append(0.0 if t < TRUST_BLOCK_THRESHOLD else t)

        sacred_label, sacred_signed, _ = compute_sacred_consensus(labels, confs, weights=weights)

        distinct_outlets = len(set(outlets))
        for outlet, lbl, conf in zip(outlets, labels, confs):
            trust_state[outlet]["claims"] += 1
            if distinct_outlets >= 2:
                dev = compute_branch_deviation(signed_impact(lbl, conf), sacred_signed)
                if is_outlier_branch(dev, distinct_outlets):
                    trust_state[outlet]["drifts"] += 1
                trust_state[outlet]["trust"] = update_source_trust(
                    float(trust_state[outlet]["trust"]), dev
                )

        y_true.append(gt_label)
        y_base.append(base_label)
        y_sacred.append(sacred_label)

        raw_errors.append(abs(raw_signed - gt_signed))
        sacred_errors.append(abs(sacred_signed - gt_signed))

    n = len(y_true)
    base_acc = sum(1 for a, b in zip(y_true, y_base) if a == b) / n if n else 0.0
    sacred_acc = sum(1 for a, b in zip(y_true, y_sacred) if a == b) / n if n else 0.0

    source_summary = {}
    for outlet, st_data in sorted(trust_state.items(), key=lambda x: x[1]["trust"], reverse=True):
        t = float(st_data["trust"])
        source_summary[outlet] = {
            "trust_score": round(t, 4),
            "status": classify_source_status(t),
            "claims": st_data["claims"],
            "drift_incidents": st_data["drifts"],
        }

    return {
        "num_events": n,
        "baseline_accuracy": round(base_acc, 4),
        "baseline_macro_f1": round(compute_macro_f1(y_true, y_base), 4),
        "baseline_mean_distortion": round(sum(raw_errors) / n, 4) if n else 0.0,
        "sacred_accuracy": round(sacred_acc, 4),
        "sacred_macro_f1": round(compute_macro_f1(y_true, y_sacred), 4),
        "sacred_mean_distortion": round(sum(sacred_errors) / n, 4) if n else 0.0,
        "source_profiles": source_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sacred Consensus ablation benchmark.")
    parser.add_argument(
        "--input",
        default=os.path.join("consensus", "benchmark_events.json"),
        help="Path to benchmark JSON file.",
    )
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        events = json.load(f)

    report = run_ablation(events)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
