"""Reproducible near-duplicate and syndication detection benchmark evaluation.

Evaluates MinHash, SimHash, character n-gram TF-IDF cosine, and Hybrid
(body-gated MinHash + TF-IDF cosine), plus optional dense SBERT embeddings,
across threshold sweeps on controlled Hindi news test cases.

Usage:
    python -m research.experiments.evaluate_dedup
    python -m research.experiments.evaluate_dedup --with-dense
"""

import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from preprocessing.dedup import compute_pair_similarity

DEFAULT_BENCHMARK_PATH = os.path.join("research", "datasets", "dedup_benchmark.json")


def compute_binary_metrics(y_true: Sequence[bool], y_pred: Sequence[bool]) -> Dict[str, float]:
    """Compute precision, recall, F1, and accuracy for binary duplicate labels."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and yp)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and (not yp))
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and (not yp))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / len(y_true) if y_true else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def score_pairs(
    pairs: List[Dict[str, Any]],
    method: str,
    body_guard: bool = True,
    embeddings_by_pair: Optional[Dict[str, Tuple[List[float], List[float]]]] = None,
) -> List[float]:
    """Compute similarity scores for all benchmark pairs under a given method."""
    scores: List[float] = []
    for p in pairs:
        emb_a = emb_b = None
        if method == "embedding_cosine" and embeddings_by_pair is not None:
            emb_a, emb_b = embeddings_by_pair[p["pair_id"]]
        scores.append(
            compute_pair_similarity(
                p["text_a"],
                p["text_b"],
                method=method,
                body_guard=body_guard,
                embed_a=emb_a,
                embed_b=emb_b,
            )
        )
    return scores


def evaluate_method_sweep(
    pairs: List[Dict[str, Any]],
    method: str,
    thresholds: Sequence[float],
    body_guard: bool = True,
    embeddings_by_pair: Optional[Dict[str, Tuple[List[float], List[float]]]] = None,
) -> Dict[str, Any]:
    """Sweep thresholds for a method and return best F1, @0.92 reference, and per-category stats."""
    y_true = [bool(p["is_duplicate"]) for p in pairs]
    scores = score_pairs(
        pairs, method=method, body_guard=body_guard, embeddings_by_pair=embeddings_by_pair
    )

    sweep_results = []
    best_entry: Optional[Dict[str, Any]] = None
    ref_092_entry: Optional[Dict[str, Any]] = None

    for th in thresholds:
        y_pred = [s >= th for s in scores]
        metrics = compute_binary_metrics(y_true, y_pred)
        entry = {"threshold": round(float(th), 4), **metrics}
        sweep_results.append(entry)
        if abs(th - 0.92) < 1e-6:
            ref_092_entry = entry
        if best_entry is None or (
            entry["f1"],
            entry["precision"],
            entry["recall"],
        ) > (
            best_entry["f1"],
            best_entry["precision"],
            best_entry["recall"],
        ):
            best_entry = entry

    assert best_entry is not None
    best_th = best_entry["threshold"]
    cat_stats: Dict[str, Dict[str, Any]] = {}
    by_cat: Dict[str, List[Tuple[bool, bool, float]]] = defaultdict(list)
    for p, sc in zip(pairs, scores):
        by_cat[p["category"]].append((bool(p["is_duplicate"]), sc >= best_th, sc))

    for cat, rows in sorted(by_cat.items()):
        correct = sum(1 for yt, yp, _ in rows if yt == yp)
        mean_score = sum(sc for _, _, sc in rows) / len(rows)
        cat_stats[cat] = {
            "count": len(rows),
            "correct": correct,
            "rate": round(correct / len(rows), 4),
            "mean_score": round(mean_score, 4),
        }

    return {
        "method": method,
        "body_guard": body_guard,
        "best": best_entry,
        "at_0_92": ref_092_entry,
        "category_breakdown_at_best": cat_stats,
        "sweep": sweep_results,
    }


def run_evaluation(
    benchmark_path: str = DEFAULT_BENCHMARK_PATH,
    with_dense: bool = False,
) -> Dict[str, Any]:
    """Run full reproducible benchmark evaluation across all configured detectors."""
    with open(benchmark_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    thresholds = sorted({round(0.20 + 0.05 * i, 2) for i in range(16)} | {0.42, 0.48, 0.78, 0.92})

    configs = [
        ("minhash", False),
        ("simhash", False),
        ("tfidf_cosine", False),
        ("hybrid", False),
        ("hybrid", True),
    ]

    reports: Dict[str, Any] = {}
    for method, guard in configs:
        key = f"{method}{'_body_guard' if guard else ''}"
        reports[key] = evaluate_method_sweep(
            pairs, method=method, thresholds=thresholds, body_guard=guard
        )

    if with_dense:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("l3cube-pune/hindi-sentence-bert-nli")
            unique_texts = list({p["text_a"] for p in pairs} | {p["text_b"] for p in pairs})
            vecs = model.encode(unique_texts, batch_size=32, show_progress_bar=False)
            vec_map = {t: v.tolist() for t, v in zip(unique_texts, vecs)}
            emb_by_pair = {p["pair_id"]: (vec_map[p["text_a"]], vec_map[p["text_b"]]) for p in pairs}
            reports["embedding_cosine"] = evaluate_method_sweep(
                pairs,
                method="embedding_cosine",
                thresholds=thresholds,
                body_guard=False,
                embeddings_by_pair=emb_by_pair,
            )
        except Exception as exc:
            reports["embedding_cosine_error"] = str(exc)

    return {
        "benchmark_path": benchmark_path,
        "num_pairs": len(pairs),
        "num_positive": sum(1 for p in pairs if p["is_duplicate"]),
        "num_negative": sum(1 for p in pairs if not p["is_duplicate"]),
        "methods": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate near-duplicate & syndication detectors.")
    parser.add_argument("--input", default=DEFAULT_BENCHMARK_PATH, help="Benchmark JSON path.")
    parser.add_argument("--with-dense", action="store_true", help="Also evaluate SBERT embeddings.")
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    args = parser.parse_args()

    report = run_evaluation(benchmark_path=args.input, with_dense=args.with_dense)
    # Print compact summary (omit full sweep unless written to file)
    compact = {
        "num_pairs": report["num_pairs"],
        "num_positive": report["num_positive"],
        "num_negative": report["num_negative"],
        "summary": {
            k: {
                "best": v["best"],
                "at_0_92": v["at_0_92"],
                "category_breakdown_at_best": v["category_breakdown_at_best"],
            }
            if isinstance(v, dict) and "best" in v
            else v
            for k, v in report["methods"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
