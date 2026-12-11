"""Reproducible benchmarking framework for Hindi news event clustering.

Evaluates:
- Encoders: TF-IDF baseline, Hindi Sentence-BERT, Multilingual Sentence-BERT
- Algorithms: Existing UMAP + HDBSCAN, Agglomerative clustering, Incremental clustering
- Temporal Constraints: unbounded, fixed_72h, fixed_168h, adaptive category-aware
- Metrics: ARI, NMI, B-Cubed Precision/Recall/F1, Cluster Purity, False Merges, False Splits

Usage:
    python -m research.experiments.benchmark_clustering
    python -m research.experiments.benchmark_clustering --with-sbert
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.pairwise import cosine_similarity

from clustering.cluster import (
    HDBSCAN_MIN_CLUSTER_SIZE,
    INCREMENTAL_SIM_THRESHOLD,
    UMAP_N_COMPONENTS,
    UMAP_N_NEIGHBORS,
    assign_to_existing_centroids,
    get_temporal_window_hours,
)
from reproducibility import set_global_seed

DEFAULT_CONFIG_PATH = os.path.join("research", "configs", "clustering_benchmark_config.json")
RESULTS_DIR = Path("research") / "results"


def _parse_ts(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def compute_bcubed_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
) -> Tuple[float, float, float]:
    """Compute exact Bagga & Baldwin (1998) B-Cubed Precision, Recall, and F1."""
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0

    true_clusters: Dict[Any, set] = defaultdict(set)
    pred_clusters: Dict[Any, set] = defaultdict(set)
    for idx, (gt, pr) in enumerate(zip(y_true, y_pred)):
        true_clusters[gt].add(idx)
        pred_clusters[pr].add(idx)

    prec_sum = 0.0
    rec_sum = 0.0
    for idx, (gt, pr) in enumerate(zip(y_true, y_pred)):
        overlap = len(true_clusters[gt] & pred_clusters[pr])
        prec_sum += overlap / len(pred_clusters[pr])
        rec_sum += overlap / len(true_clusters[gt])

    b3_p = prec_sum / n
    b3_r = rec_sum / n
    b3_f1 = (2 * b3_p * b3_r / (b3_p + b3_r)) if (b3_p + b3_r) > 0 else 0.0
    return b3_p, b3_r, b3_f1


def compute_cluster_purity(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Compute cluster purity: (1/N) * sum_k max_j |C_k intersect G_j|."""
    n = len(y_true)
    if n == 0:
        return 0.0
    by_pred: Dict[Any, List[Any]] = defaultdict(list)
    for gt, pr in zip(y_true, y_pred):
        by_pred[pr].append(gt)
    correct = sum(Counter(gts).most_common(1)[0][1] for gts in by_pred.values())
    return correct / n


def compute_pairwise_errors(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
) -> Dict[str, Any]:
    """Count exact pairwise false merges and false splits."""
    n = len(y_true)
    false_merges = 0
    false_splits = 0
    true_same = 0
    true_diff = 0
    merge_pairs: List[Tuple[int, int]] = []
    split_pairs: List[Tuple[int, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            same_gt = y_true[i] == y_true[j]
            same_pr = y_pred[i] == y_pred[j]
            if same_gt:
                true_same += 1
                if not same_pr:
                    false_splits += 1
                    split_pairs.append((i, j))
            else:
                true_diff += 1
                if same_pr:
                    false_merges += 1
                    merge_pairs.append((i, j))

    return {
        "false_merges": false_merges,
        "false_splits": false_splits,
        "false_merge_rate": round(false_merges / true_diff, 4) if true_diff else 0.0,
        "false_split_rate": round(false_splits / true_same, 4) if true_same else 0.0,
        "merge_pairs": merge_pairs,
        "split_pairs": split_pairs,
    }


def evaluate_clustering(y_true: Sequence[Any], y_pred: Sequence[Any]) -> Dict[str, Any]:
    """Compute all 6 core clustering metrics plus pairwise error counts."""
    ari = float(adjusted_rand_score(y_true, y_pred))
    nmi = float(normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic"))
    b3_p, b3_r, b3_f1 = compute_bcubed_metrics(y_true, y_pred)
    purity = compute_cluster_purity(y_true, y_pred)
    pair_err = compute_pairwise_errors(y_true, y_pred)

    return {
        "ari": round(ari, 4),
        "nmi": round(nmi, 4),
        "bcubed_precision": round(b3_p, 4),
        "bcubed_recall": round(b3_r, 4),
        "bcubed_f1": round(b3_f1, 4),
        "purity": round(purity, 4),
        "false_merges": pair_err["false_merges"],
        "false_splits": pair_err["false_splits"],
        "false_merge_rate": pair_err["false_merge_rate"],
        "false_split_rate": pair_err["false_split_rate"],
        "num_pred_clusters": len(set(y_pred)),
        "num_gold_clusters": len(set(y_true)),
    }


def encode_tfidf(texts: Sequence[str], cfg: Mapping[str, Any]) -> np.ndarray:
    vec = TfidfVectorizer(
        analyzer=cfg.get("analyzer", "char_wb"),
        ngram_range=tuple(cfg.get("ngram_range", [3, 5])),
        sublinear_tf=bool(cfg.get("sublinear_tf", True)),
        max_features=int(cfg.get("max_features", 20000)),
    )
    mat = vec.fit_transform(texts)
    return mat.toarray().astype(float)


def run_umap_hdbscan(
    embeddings: np.ndarray,
    seed: int = 42,
    n_neighbors: int = UMAP_N_NEIGHBORS,
    n_components: int = UMAP_N_COMPONENTS,
    min_cluster_size: int = HDBSCAN_MIN_CLUSTER_SIZE,
) -> List[int]:
    """Run the repo's existing UMAP + HDBSCAN clustering, assigning -1 noise to unique singletons."""
    import tempfile

    cache_dir = Path(tempfile.gettempdir()) / "osint_numba_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_dir))
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

    import hdbscan
    import umap

    n = len(embeddings)
    if n < min_cluster_size:
        return list(range(n))

    eff_neighbors = max(2, min(n_neighbors, n - 1))
    eff_components = min(n_components, max(2, n - 2))
    reducer = umap.UMAP(
        n_neighbors=eff_neighbors,
        n_components=eff_components,
        metric="cosine",
        random_state=seed,
    )
    reduced = reducer.fit_transform(embeddings)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
    raw_labels = clusterer.fit_predict(reduced).tolist()

    next_singleton = (max([l for l in raw_labels if l >= 0], default=-1) + 1)
    resolved: List[int] = []
    for lbl in raw_labels:
        if lbl == -1:
            resolved.append(next_singleton)
            next_singleton += 1
        else:
            resolved.append(int(lbl))
    return resolved


def run_agglomerative(
    embeddings: np.ndarray,
    texts: Sequence[str],
    timestamps: Sequence[Optional[datetime]],
    distance_threshold: float,
    temporal_mode: str = "unbounded",
    linkage: str = "average",
) -> List[int]:
    """Run cosine-distance agglomerative clustering with optional temporal constraint."""
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [0]

    sim_mat = np.clip(cosine_similarity(embeddings), -1.0, 1.0)
    dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)

    if temporal_mode != "unbounded":
        windows = [
            72.0 if temporal_mode == "fixed_72h"
            else (168.0 if temporal_mode == "fixed_168h" else get_temporal_window_hours(t))
            for t in texts
        ]
        for i in range(n):
            for j in range(i + 1, n):
                ti, tj = timestamps[i], timestamps[j]
                if ti is not None and tj is not None:
                    dt_h = abs((ti - tj).total_seconds()) / 3600.0
                    max_win = min(windows[i], windows[j])
                    if dt_h > max_win:
                        dist_mat[i, j] = dist_mat[j, i] = 2.0

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage=linkage,
        distance_threshold=distance_threshold,
    )
    return clustering.fit_predict(dist_mat).tolist()


def run_incremental_clustering(
    embeddings: np.ndarray,
    texts: Sequence[str],
    timestamps: Sequence[Optional[datetime]],
    sim_threshold: float,
    temporal_mode: str = "adaptive",
) -> List[int]:
    """Simulate chronological online incremental centroid assignment + online new-event spawn."""
    n = len(embeddings)
    if n == 0:
        return []

    # Sort chronologically as articles arrive in an online stream
    order = sorted(
        range(n),
        key=lambda i: (timestamps[i] or datetime.min, i),
    )

    centroids: Dict[int, np.ndarray] = {}
    centroid_members: Dict[int, List[np.ndarray]] = defaultdict(list)
    event_ts: Dict[int, Optional[datetime]] = {}
    event_windows: Dict[int, float] = {}
    pred_by_orig_idx: Dict[int, int] = {}
    next_eid = 1

    for idx in order:
        vec = embeddings[idx : idx + 1]
        pid_arr = np.array([idx])
        p_ts_map = {idx: timestamps[idx]}

        if not centroids:
            eid = next_eid
            next_eid += 1
            centroids[eid] = embeddings[idx]
            centroid_members[eid].append(embeddings[idx])
            event_ts[eid] = timestamps[idx]
            event_windows[eid] = (
                72.0 if temporal_mode == "fixed_72h"
                else (168.0 if temporal_mode == "fixed_168h" else get_temporal_window_hours(texts[idx]))
            )
            pred_by_orig_idx[idx] = eid
            continue

        if temporal_mode == "unbounded":
            assigned, _ = assign_to_existing_centroids(
                pid_arr, vec, centroids, threshold=sim_threshold
            )
        else:
            assigned, _ = assign_to_existing_centroids(
                pid_arr,
                vec,
                centroids,
                threshold=sim_threshold,
                post_timestamps=p_ts_map,
                event_timestamps=event_ts,
                event_windows_hours=event_windows,
            )

        if assigned:
            eid = assigned[0][0]
            centroid_members[eid].append(embeddings[idx])
            centroids[eid] = np.mean(centroid_members[eid], axis=0)
            if timestamps[idx] is not None and (
                event_ts[eid] is None or timestamps[idx] > event_ts[eid]
            ):
                event_ts[eid] = timestamps[idx]
            pred_by_orig_idx[idx] = eid
        else:
            eid = next_eid
            next_eid += 1
            centroids[eid] = embeddings[idx]
            centroid_members[eid].append(embeddings[idx])
            event_ts[eid] = timestamps[idx]
            event_windows[eid] = (
                72.0 if temporal_mode == "fixed_72h"
                else (168.0 if temporal_mode == "fixed_168h" else get_temporal_window_hours(texts[idx]))
            )
            pred_by_orig_idx[idx] = eid

    return [pred_by_orig_idx[i] for i in range(n)]


def analyze_event_sizes(
    records: Sequence[Dict[str, Any]],
    y_true: Sequence[str],
    y_pred: Sequence[int],
) -> Dict[str, Dict[str, Any]]:
    """Evaluate B-Cubed Precision/Recall/F1 grouped by gold event size buckets."""
    n = len(records)
    true_clusters: Dict[str, set] = defaultdict(set)
    pred_clusters: Dict[int, set] = defaultdict(set)
    for idx, (gt, pr) in enumerate(zip(y_true, y_pred)):
        true_clusters[gt].add(idx)
        pred_clusters[pr].add(idx)

    buckets: Dict[str, List[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        sz = int(rec.get("gold_event_size", len(true_clusters[y_true[idx]])))
        if sz == 1:
            b = "singleton (1)"
        elif sz <= 3:
            b = "small (2-3)"
        elif sz <= 5:
            b = "medium (4-5)"
        else:
            b = "large (6+)"
        buckets[b].append(idx)

    out: Dict[str, Dict[str, Any]] = {}
    for b_name in ("singleton (1)", "small (2-3)", "medium (4-5)", "large (6+)"):
        idxs = buckets.get(b_name, [])
        if not idxs:
            continue
        p_sum = sum(len(true_clusters[y_true[i]] & pred_clusters[y_pred[i]]) / len(pred_clusters[y_pred[i]]) for i in idxs)
        r_sum = sum(len(true_clusters[y_true[i]] & pred_clusters[y_pred[i]]) / len(true_clusters[y_true[i]]) for i in idxs)
        p = p_sum / len(idxs)
        r = r_sum / len(idxs)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        out[b_name] = {
            "num_articles": len(idxs),
            "bcubed_precision": round(p, 4),
            "bcubed_recall": round(r, 4),
            "bcubed_f1": round(f1, 4),
        }
    return out


def analyze_recurring_pairs(
    records: Sequence[Dict[str, Any]],
    y_pred: Sequence[int],
) -> Dict[str, Any]:
    """Check whether real recurring topic pairs separated by weeks are kept distinct."""
    by_eid: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_eid[r["gold_event_id"]].append(idx)

    recurring_checks = [
        ("delimitation_nov_vs_dec", "ev_delimitation_nov", "ev_maharashtra_delim_dec"),
        ("india_bloc_nov_vs_dec", "ev_india_bloc_nov", "ev_india_bloc_dec"),
        ("supreme_court_oct_vs_dec", "ev_delhi_police_sc_oct", "ev_ews_sc"),
    ]
    details: Dict[str, Any] = {}
    false_recurring_merges = 0
    evaluated = 0
    for name, eid_a, eid_b in recurring_checks:
        idxs_a = by_eid.get(eid_a, [])
        idxs_b = by_eid.get(eid_b, [])
        if not idxs_a or not idxs_b:
            continue
        evaluated += 1
        preds_a = {y_pred[i] for i in idxs_a}
        preds_b = {y_pred[i] for i in idxs_b}
        merged = bool(preds_a & preds_b)
        if merged:
            false_recurring_merges += 1
        details[name] = {"merged_falsely": merged, "preds_a": sorted(preds_a), "preds_b": sorted(preds_b)}

    return {
        "evaluated_recurring_pairs": evaluated,
        "false_recurring_merges": false_recurring_merges,
        "details": details,
    }


def extract_error_examples(
    records: Sequence[Dict[str, Any]],
    y_true: Sequence[str],
    y_pred: Sequence[int],
    max_examples: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract representative false-merge and false-split article pairs for error analysis."""
    pair_err = compute_pairwise_errors(y_true, y_pred)
    merges = []
    for i, j in pair_err["merge_pairs"][:max_examples]:
        merges.append(
            {
                "event_a": y_true[i],
                "event_b": y_true[j],
                "outlet_a": records[i]["outlet"],
                "outlet_b": records[j]["outlet"],
                "text_a": records[i]["cleaned_text"][:100],
                "text_b": records[j]["cleaned_text"][:100],
            }
        )
    splits = []
    for i, j in pair_err["split_pairs"][:max_examples]:
        splits.append(
            {
                "gold_event": y_true[i],
                "outlet_a": records[i]["outlet"],
                "outlet_b": records[j]["outlet"],
                "text_a": records[i]["cleaned_text"][:100],
                "text_b": records[j]["cleaned_text"][:100],
            }
        )
    return {"false_merge_examples": merges, "false_split_examples": splits}


def generate_plots(
    test_results: Mapping[str, Dict[str, Any]],
    temporal_results: Mapping[str, Dict[str, Any]],
    size_analysis: Mapping[str, Dict[str, Any]],
    out_dir: Path = RESULTS_DIR,
) -> List[str]:
    """Generate comparative metric, temporal ablation, and event-size charts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # 1. Comparative metrics bar chart across methods on held-out test set
    methods = list(test_results.keys())
    metric_keys = ["ari", "nmi", "bcubed_f1", "purity"]
    x = np.arange(len(methods))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 5))
    for k_idx, mk in enumerate(metric_keys):
        vals = [test_results[m][mk] for m in methods]
        ax.bar(x + (k_idx - 1.5) * width, vals, width, label=mk.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Hindi News Event Clustering Comparison (Held-Out Test Split)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p1 = out_dir / "clustering_metrics_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Temporal constraint comparison (full gold corpus including multi-week recurring events)
    t_modes = list(temporal_results.keys())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b3_vals = [temporal_results[m]["bcubed_f1"] for m in t_modes]
    fm_vals = [temporal_results[m]["false_merges"] for m in t_modes]
    fs_vals = [temporal_results[m]["false_splits"] for m in t_modes]

    ax1_x = np.arange(len(t_modes))
    ax.bar(ax1_x - 0.18, b3_vals, 0.35, label="B-Cubed F1", color="#2F9E8F")
    ax.set_xticks(ax1_x)
    ax.set_xticklabels(t_modes, fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("B-Cubed F1")

    ax2 = ax.twinx()
    ax2.plot(ax1_x, fm_vals, marker="o", color="#E0654F", label="False Merges")
    ax2.plot(ax1_x, fs_vals, marker="s", color="#E0A83F", label="False Splits")
    ax2.set_ylabel("Pairwise Error Count")

    ax.set_title("Effect of Temporal Constraints on Incremental Clustering")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left")
    p2 = out_dir / "clustering_temporal_ablation.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Event size breakdown for best method
    buckets = list(size_analysis.keys())
    if buckets:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bx = np.arange(len(buckets))
        ax.bar(bx - 0.2, [size_analysis[b]["bcubed_precision"] for b in buckets], 0.2, label="B3 Precision")
        ax.bar(bx, [size_analysis[b]["bcubed_recall"] for b in buckets], 0.2, label="B3 Recall")
        ax.bar(bx + 0.2, [size_analysis[b]["bcubed_f1"] for b in buckets], 0.2, label="B3 F1")
        ax.set_xticks(bx)
        ax.set_xticklabels(buckets)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("B-Cubed Performance Across Event Size Buckets")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        p3 = out_dir / "clustering_event_size_analysis.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(str(p3))

    return saved


def run_benchmark(
    config_path: str = DEFAULT_CONFIG_PATH,
    with_sbert: bool = False,
    generate_visuals: bool = True,
) -> Dict[str, Any]:
    """Execute leak-free clustering benchmark across configured encoders and algorithms."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    gold_path = cfg["gold_dataset_path"]
    records = []
    with open(gold_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    dev_eids = set(cfg["split"]["dev_event_ids"])
    dev_idx = [i for i, r in enumerate(records) if r["gold_event_id"] in dev_eids]
    test_idx = [i for i, r in enumerate(records) if r["gold_event_id"] not in dev_eids]

    # Verify zero event-level leakage
    assert not ({records[i]["gold_event_id"] for i in dev_idx} & {records[i]["gold_event_id"] for i in test_idx})

    all_texts = [r["cleaned_text"] for r in records]
    all_ts = [_parse_ts(r.get("published_at")) for r in records]
    all_gt = [r["gold_event_id"] for r in records]

    dev_records = [records[i] for i in dev_idx]
    test_records = [records[i] for i in test_idx]
    dev_texts = [all_texts[i] for i in dev_idx]
    test_texts = [all_texts[i] for i in test_idx]
    dev_ts = [all_ts[i] for i in dev_idx]
    test_ts = [all_ts[i] for i in test_idx]
    dev_gt = [all_gt[i] for i in dev_idx]
    test_gt = [all_gt[i] for i in test_idx]

    encoders_to_run: Dict[str, np.ndarray] = {
        "tfidf": encode_tfidf(all_texts, cfg["encoders"]["tfidf"])
    }
    skipped_encoders: Dict[str, str] = {}

    if with_sbert:
        for enc_key in ("hindi_sbert", "multilingual_sbert"):
            model_name = cfg["encoders"][enc_key]["model_name"]
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(model_name)
                encoders_to_run[enc_key] = model.encode(all_texts, batch_size=32, show_progress_bar=False)
            except Exception as exc:
                skipped_encoders[enc_key] = f"{model_name}: {exc}"

    test_summary: Dict[str, Dict[str, Any]] = {}
    tuned_params: Dict[str, Any] = {}
    temporal_ablation: Dict[str, Dict[str, Any]] = {}
    error_reports: Dict[str, Any] = {}
    best_full_preds: Optional[List[int]] = None
    best_method_name = ""
    best_test_b3_f1 = -1.0

    for enc_name, full_embeds in encoders_to_run.items():
        dev_emb = full_embeds[dev_idx]
        test_emb = full_embeds[test_idx]

        # 1. Existing Repo UMAP + HDBSCAN
        umap_cfg = cfg["algorithms"]["existing_umap_hdbscan"]
        pred_umap = run_umap_hdbscan(
            test_emb,
            seed=seed,
            n_neighbors=int(umap_cfg["umap_n_neighbors"]),
            n_components=int(umap_cfg["umap_n_components"]),
            min_cluster_size=int(umap_cfg["hdbscan_min_cluster_size"]),
        )
        m_umap_key = f"{enc_name}__umap_hdbscan"
        test_summary[m_umap_key] = evaluate_clustering(test_gt, pred_umap)

        # 2. Tune Agglomerative distance_threshold strictly on dev split
        best_agg_th = 0.65
        best_agg_f1 = -1.0
        for th in cfg["algorithms"]["agglomerative"]["dev_distance_threshold_grid"]:
            p_dev = run_agglomerative(dev_emb, dev_texts, dev_ts, distance_threshold=float(th), temporal_mode="unbounded")
            sc = evaluate_clustering(dev_gt, p_dev)["bcubed_f1"]
            if sc > best_agg_f1:
                best_agg_f1 = sc
                best_agg_th = float(th)
        tuned_params[f"{enc_name}__agglomerative_threshold"] = best_agg_th

        for t_mode in ("unbounded", "adaptive"):
            p_test = run_agglomerative(
                test_emb, test_texts, test_ts, distance_threshold=best_agg_th, temporal_mode=t_mode
            )
            key = f"{enc_name}__agglomerative_{t_mode}"
            res = evaluate_clustering(test_gt, p_test)
            test_summary[key] = res
            error_reports[key] = extract_error_examples(test_records, test_gt, p_test)
            if res["bcubed_f1"] > best_test_b3_f1:
                best_test_b3_f1 = res["bcubed_f1"]
                best_method_name = key
                best_full_preds = run_agglomerative(
                    full_embeds, all_texts, all_ts, distance_threshold=best_agg_th, temporal_mode=t_mode
                )

        # 3. Tune Incremental sim_threshold strictly on dev split
        best_inc_th = INCREMENTAL_SIM_THRESHOLD
        best_inc_f1 = -1.0
        for th in cfg["algorithms"]["incremental"]["dev_sim_threshold_grid"]:
            p_dev = run_incremental_clustering(dev_emb, dev_texts, dev_ts, sim_threshold=float(th), temporal_mode="adaptive")
            sc = evaluate_clustering(dev_gt, p_dev)["bcubed_f1"]
            if sc > best_inc_f1:
                best_inc_f1 = sc
                best_inc_th = float(th)
        tuned_params[f"{enc_name}__incremental_threshold"] = best_inc_th

        # Also evaluate existing repo default threshold 0.78 on incremental
        p_repo_inc = run_incremental_clustering(
            test_emb, test_texts, test_ts, sim_threshold=INCREMENTAL_SIM_THRESHOLD, temporal_mode="unbounded"
        )
        test_summary[f"{enc_name}__incremental_repo_0.78"] = evaluate_clustering(test_gt, p_repo_inc)

        for t_mode in cfg["algorithms"]["incremental"]["temporal_modes"]:
            p_test = run_incremental_clustering(
                test_emb, test_texts, test_ts, sim_threshold=best_inc_th, temporal_mode=t_mode
            )
            key = f"{enc_name}__incremental_{t_mode}"
            res = evaluate_clustering(test_gt, p_test)
            test_summary[key] = res
            error_reports[key] = extract_error_examples(test_records, test_gt, p_test)
            if res["bcubed_f1"] > best_test_b3_f1:
                best_test_b3_f1 = res["bcubed_f1"]
                best_method_name = key
                best_full_preds = run_incremental_clustering(
                    full_embeds, all_texts, all_ts, sim_threshold=best_inc_th, temporal_mode=t_mode
                )

        # Temporal ablation on full gold corpus (includes recurring multi-month events)
        if enc_name == "tfidf":
            for t_mode in cfg["algorithms"]["incremental"]["temporal_modes"]:
                p_full = run_incremental_clustering(
                    full_embeds, all_texts, all_ts, sim_threshold=best_inc_th, temporal_mode=t_mode
                )
                ev = evaluate_clustering(all_gt, p_full)
                ev["recurring_check"] = analyze_recurring_pairs(records, p_full)
                temporal_ablation[t_mode] = ev

    assert best_full_preds is not None
    size_analysis = analyze_event_sizes(records, all_gt, best_full_preds)

    plot_paths: List[str] = []
    if generate_visuals:
        plot_paths = generate_plots(test_summary, temporal_ablation, size_analysis)

    report = {
        "experiment_name": cfg["experiment_name"],
        "seed": seed,
        "dataset": {
            "total_articles": len(records),
            "total_gold_events": len(set(all_gt)),
            "dev_articles": len(dev_records),
            "dev_events": len(set(dev_gt)),
            "test_articles": len(test_records),
            "test_events": len(set(test_gt)),
        },
        "tuned_hyperparameters_on_dev": tuned_params,
        "skipped_encoders": skipped_encoders,
        "test_results": test_summary,
        "temporal_ablation_full_gold": temporal_ablation,
        "best_method": best_method_name,
        "event_size_analysis_best_method": size_analysis,
        "error_analysis": error_reports,
        "plots": plot_paths,
    }
    return report


def render_markdown_report(report: Mapping[str, Any]) -> str:
    ds = report["dataset"]
    lines = [
        "# Hindi News Event Clustering Benchmark Report",
        "",
        f"- **Dataset:** {ds['total_articles']} real annotated Hindi/code-mixed articles across {ds['total_gold_events']} gold events",
        f"- **Leak-Free Split:** Dev = {ds['dev_articles']} articles ({ds['dev_events']} events) | Test = {ds['test_articles']} articles ({ds['test_events']} events), zero event overlap",
        f"- **Dev-Tuned Hyperparameters:** `{json.dumps(report['tuned_hyperparameters_on_dev'])}`",
        "",
        "## 1. Comparative Results (Held-Out Test Split)",
        "",
        "| Method | ARI | NMI | B3-P | B3-R | B3-F1 | Purity | False Merges | False Splits | Clusters (Pred/Gold) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m, v in report["test_results"].items():
        lines.append(
            f"| `{m}` | {v['ari']:.4f} | {v['nmi']:.4f} | {v['bcubed_precision']:.4f} | "
            f"{v['bcubed_recall']:.4f} | {v['bcubed_f1']:.4f} | {v['purity']:.4f} | "
            f"{v['false_merges']} | {v['false_splits']} | {v['num_pred_clusters']}/{v['num_gold_clusters']} |"
        )

    lines.extend([
        "",
        "## 2. Temporal Constraints & Recurring Events (Full 74-Article Corpus)",
        "",
        "| Temporal Mode | ARI | NMI | B3-F1 | Purity | False Merges | False Splits | Recurring False Merges |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for t_mode, v in report["temporal_ablation_full_gold"].items():
        rc = v["recurring_check"]
        lines.append(
            f"| `{t_mode}` | {v['ari']:.4f} | {v['nmi']:.4f} | {v['bcubed_f1']:.4f} | {v['purity']:.4f} | "
            f"{v['false_merges']} | {v['false_splits']} | {rc['false_recurring_merges']}/{rc['evaluated_recurring_pairs']} |"
        )

    lines.extend([
        "",
        f"## 3. Event Size Breakdown (`{report['best_method']}`)",
        "",
        "| Event Size Bucket | Articles | B3 Precision | B3 Recall | B3 F1 |",
        "|---|---:|---:|---:|---:|",
    ])
    for b_name, bv in report["event_size_analysis_best_method"].items():
        lines.append(
            f"| `{b_name}` | {bv['num_articles']} | {bv['bcubed_precision']:.4f} | {bv['bcubed_recall']:.4f} | {bv['bcubed_f1']:.4f} |"
        )

    if report["skipped_encoders"]:
        lines.extend(["", "## 4. Skipped Encoders (Environment Blockers)", ""])
        for enc, err in report["skipped_encoders"].items():
            lines.append(f"- **`{enc}`**: `{err}`")

    lines.extend(["", "## 5. Error Analysis (Sample False Merges & Splits)", ""])
    best_errs = report["error_analysis"].get(report["best_method"], {})
    lines.append(f"### Best Method (`{report['best_method']}`)")
    lines.append(f"- False merge examples: {len(best_errs.get('false_merge_examples', []))}")
    for ex in best_errs.get("false_merge_examples", []):
        lines.append(f"  - `{ex['event_a']}` vs `{ex['event_b']}` ({ex['outlet_a']} / {ex['outlet_b']}): `{ex['text_a']}` || `{ex['text_b']}`")
    lines.append(f"- False split examples: {len(best_errs.get('false_split_examples', []))}")
    for ex in best_errs.get("false_split_examples", []):
        lines.append(f"  - `{ex['gold_event']}` ({ex['outlet_a']} / {ex['outlet_b']}): `{ex['text_a']}` || `{ex['text_b']}`")

    if report["plots"]:
        lines.extend(["", "## 6. Generated Visualizations", ""])
        for p in report["plots"]:
            lines.append(f"- `{p}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hindi news event clustering methods.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--with-sbert", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(config_path=args.config, with_sbert=args.with_sbert)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "clustering_benchmark_results.json"
    md_path = RESULTS_DIR / "clustering_benchmark_report.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown_report(report))

    print(render_markdown_report(report))


if __name__ == "__main__":
    main()
