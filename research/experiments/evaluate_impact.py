"""Reproducible entity-conditioned NLI evaluation across context modes and templates.

Compares:
- Context modes: full-article baseline vs. target_sentence vs. window (+ discourse context)
- Hypothesis templates: Hindi ('hi') vs. English ('en')
- Metrics: Macro-F1, per-class F1, ECE & Brier calibration, continuous intensity MAE/RMSE/r,
  and per-category error breakdowns.

Usage:
    python -m research.experiments.evaluate_impact
    python -m research.experiments.evaluate_impact --output research/results/impact_eval.json
"""

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from impact.classify import MODEL_NAME, classify_texts_for_entity

DEFAULT_BENCHMARK_PATH = os.path.join("research", "datasets", "impact_benchmark.json")
CLASSES = ("positive", "negative", "neutral")


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> Dict[str, Any]:
    """Compute Accuracy, Macro-F1, and per-class Precision/Recall/F1."""
    n = len(y_true)
    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / n if n else 0.0
    per_class: Dict[str, Dict[str, float]] = {}
    f1_list: List[float] = []

    for cls in CLASSES:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(1 for yt in y_true if yt == cls),
        }
        f1_list.append(f1)

    macro_f1 = sum(f1_list) / len(CLASSES)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def compute_calibration_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    prob_dicts: Sequence[Dict[str, float]],
    num_bins: int = 5,
) -> Dict[str, float]:
    """Compute Expected Calibration Error (ECE), multi-class Brier score, and confidence gap."""
    n = len(y_true)
    if n == 0:
        return {"ece": 0.0, "brier_score": 0.0, "mean_confidence": 0.0, "overconfidence_gap": 0.0}

    # Multi-class Brier score
    brier_sum = 0.0
    for yt, probs in zip(y_true, prob_dicts):
        for cls in CLASSES:
            target = 1.0 if yt == cls else 0.0
            brier_sum += (float(probs.get(cls, 0.0)) - target) ** 2
    brier = brier_sum / n

    # Equal-width ECE over top-1 confidence
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        indices = [
            i
            for i, c in enumerate(confidences)
            if (lo <= c < hi) or (b == num_bins - 1 and math.isclose(c, 1.0))
        ]
        if not indices:
            continue
        bin_acc = sum(1 for i in indices if y_true[i] == y_pred[i]) / len(indices)
        bin_conf = sum(confidences[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(bin_acc - bin_conf)

    mean_conf = sum(confidences) / n
    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / n
    return {
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "mean_confidence": round(mean_conf, 4),
        "overconfidence_gap": round(mean_conf - acc, 4),
    }


def compute_intensity_metrics(
    gt_intensities: Sequence[float],
    pred_intensities: Sequence[float],
    prob_dicts: Sequence[Dict[str, float]],
) -> Dict[str, float]:
    """Evaluate continuous sentiment intensity against ground truth and polarity margin."""
    n = len(gt_intensities)
    if n == 0:
        return {"mae": 0.0, "rmse": 0.0, "pearson_r": 0.0, "mean_abs_margin": 0.0}

    errors = [p - g for g, p in zip(gt_intensities, pred_intensities)]
    mae = sum(abs(e) for e in errors) / n
    rmse = math.sqrt(sum(e * e for e in errors) / n)

    mean_g = sum(gt_intensities) / n
    mean_p = sum(pred_intensities) / n
    num = sum((g - mean_g) * (p - mean_p) for g, p in zip(gt_intensities, pred_intensities))
    den_g = math.sqrt(sum((g - mean_g) ** 2 for g in gt_intensities))
    den_p = math.sqrt(sum((p - mean_p) ** 2 for p in pred_intensities))
    pearson_r = num / (den_g * den_p) if den_g > 0 and den_p > 0 else 0.0

    margins = [abs(float(pr.get("positive", 0.0)) - float(pr.get("negative", 0.0))) for pr in prob_dicts]
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "pearson_r": round(pearson_r, 4),
        "mean_abs_margin": round(sum(margins) / n, 4),
    }


def evaluate_predictions(
    examples: Sequence[Dict[str, Any]],
    predictions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute full classification, calibration, intensity, and error-category report."""
    y_true = [ex["ground_truth_label"] for ex in examples]
    y_pred = [pr["impact_label"] for pr in predictions]
    confs = [float(pr["confidence"]) for pr in predictions]
    prob_dicts = [pr["probs"] for pr in predictions]
    gt_int = [float(ex["ground_truth_intensity"]) for ex in examples]
    pred_int = [float(pr["sentiment_score"]) for pr in predictions]

    cls_metrics = compute_classification_metrics(y_true, y_pred)
    cal_metrics = compute_calibration_metrics(y_true, y_pred, confs, prob_dicts)
    int_metrics = compute_intensity_metrics(gt_int, pred_int, prob_dicts)

    by_category: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    confusion_pairs: Counter[str] = Counter()
    for ex, pr in zip(examples, predictions):
        yt = ex["ground_truth_label"]
        yp = pr["impact_label"]
        by_category[ex["category"]].append((ex["id"], yt, yp))
        if yt != yp:
            confusion_pairs[f"{yt}->{yp}"] += 1

    error_categories: Dict[str, Dict[str, Any]] = {}
    for cat, items in sorted(by_category.items()):
        correct = sum(1 for _, yt, yp in items if yt == yp)
        failed_ids = [eid for eid, yt, yp in items if yt != yp]
        error_categories[cat] = {
            "count": len(items),
            "correct": correct,
            "accuracy": round(correct / len(items), 4),
            "error_count": len(failed_ids),
            "failed_ids": failed_ids,
        }

    return {
        **cls_metrics,
        "calibration": cal_metrics,
        "continuous_intensity": int_metrics,
        "error_categories": error_categories,
        "confusion_errors": dict(confusion_pairs),
    }


def run_impact_ablation(
    classifier: Any,
    benchmark_path: str = DEFAULT_BENCHMARK_PATH,
) -> Dict[str, Any]:
    """Run all 6 (context_mode x template_lang) configurations against the real NLI model."""
    with open(benchmark_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    examples = payload["examples"]

    conditions = [
        ("full", "hi"),
        ("target_sentence", "hi"),
        ("window", "hi"),
        ("full", "en"),
        ("target_sentence", "en"),
        ("window", "en"),
    ]

    results: Dict[str, Any] = {}
    for mode, lang in conditions:
        preds: List[Dict[str, Any]] = []
        for ex in examples:
            res = classify_texts_for_entity(
                classifier=classifier,
                texts=[ex["text"]],
                canonical_name=ex["canonical_name"],
                aliases=ex.get("aliases", []),
                context_mode=mode,
                template_lang=lang,
            )[0]
            preds.append(res)

        key = f"{mode}_{lang}"
        results[key] = evaluate_predictions(examples, preds)

    return {
        "benchmark_path": benchmark_path,
        "num_examples": len(examples),
        "conditions": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate entity-conditioned Hindi NLI configurations.")
    parser.add_argument("--input", default=DEFAULT_BENCHMARK_PATH, help="Annotated benchmark JSON path.")
    parser.add_argument("--model", default=MODEL_NAME, help="HuggingFace zero-shot NLI model ID.")
    parser.add_argument("--local-only", action="store_true", help="Load model strictly from local cache.")
    parser.add_argument("--output", default="", help="Optional path to write JSON report.")
    args = parser.parse_args()

    from transformers import pipeline

    clf = pipeline(
        "zero-shot-classification",
        model=args.model,
        local_files_only=args.local_only,
    )
    report = run_impact_ablation(classifier=clf, benchmark_path=args.input)
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
