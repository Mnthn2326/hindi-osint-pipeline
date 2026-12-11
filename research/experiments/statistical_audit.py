"""Statistical validity audit across all completed Hindi OSINT & Sacred Consensus experiments.

Audits:
1. Consensus vs. Truth Discovery Baselines (24 Real+Curated Events + 10-seed Multi-Regime runs)
2. Leave-One-Out Component Ablations (10 disjoint Held-Out Test seeds)
3. Event Clustering Benchmark (Event-clustered block bootstrap over 15 held-out events)
4. Entity Extraction Benchmark (Article-clustered bootstrap + exact McNemar's test)
5. Impact 4-Class Benchmark (Article-clustered bootstrap over 22 source_article_id clusters + McNemar)
6. End-to-End Error Propagation A-E (Event-clustered bootstrap over 12 gold events + McNemar)

Methodology:
- Respects intra-event / intra-article correlation via clustered block bootstrap (`B=2000`).
- Uses exact two-sided binomial McNemar's test on paired classification outcomes.
- Computes paired Cohen's d (multi-seed) and Cohen's g (discordant proportion effect size).
- Applies Holm-Bonferroni step-down multiple-comparison correction within every family.
- Explicitly distinguishes statistically supported gains from insignificant / underpowered findings.

Usage:
    python -m research.experiments.statistical_audit
"""

import argparse
import json
import math
import os
import platform
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from entities.extract import compile_alias_matcher, extract_dict_entities_from_text
from research.baselines.truth_discovery import (
    run_confidence_weighted_voting,
    run_crh,
    run_dawid_skene,
    run_majority_voting,
    run_sacred_consensus_v1,
    run_sacred_consensus_v2,
    run_truthfinder,
)
from research.experiments.ablation_and_sensitivity import (
    build_unified_evaluation_stream,
    run_configured_sacred_consensus,
)
from research.experiments.benchmark_clustering import (
    _parse_ts,
    compute_bcubed_metrics,
    encode_tfidf,
    run_agglomerative,
    run_incremental_clustering,
    run_umap_hdbscan,
)
from research.experiments.benchmark_consensus import (
    evaluate_method_on_stream,
    generate_regime_stream,
)
from research.experiments.benchmark_entities import (
    load_dictionary_index,
    predict_for_document,
)
from research.experiments.benchmark_entities import evaluate_predictions as eval_entity_preds
from research.experiments.benchmark_impact import (
    compute_classification_metrics as impact_cls_metrics,
    predict_lexicon_rule,
    run_supervised_tfidf_logreg,
)
from research.experiments.error_propagation import (
    _load_gold_articles,
    run_condition,
)
from reproducibility import set_global_seed
from sklearn.metrics import adjusted_rand_score

RESULTS_DIR = Path("research") / "results"
TEN_SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]


def exact_mcnemar_test(y_true: Sequence[Any], pred_a: Sequence[Any], pred_b: Sequence[Any]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar's test comparing paired correctness of A vs B."""
    b = 0  # A correct, B wrong
    c = 0  # A wrong, B correct
    both_ok = 0
    both_bad = 0
    for yt, pa, pb in zip(y_true, pred_a, pred_b):
        ok_a = (pa == yt)
        ok_b = (pb == yt)
        if ok_a and not ok_b:
            b += 1
        elif ok_b and not ok_a:
            c += 1
        elif ok_a and ok_b:
            both_ok += 1
        else:
            both_bad += 1

    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
        cohen_g = 0.0
    else:
        k = min(b, c)
        binom_tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * binom_tail)
        cohen_g = abs(b / n_disc - 0.5)

    return {
        "n_total": len(y_true),
        "a_only_correct_b": b,
        "b_only_correct_c": c,
        "both_correct": both_ok,
        "both_wrong": both_bad,
        "discordant_pairs": n_disc,
        "exact_p_value": round(float(p_val), 6),
        "cohen_g": round(float(cohen_g), 4),
    }


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> List[Dict[str, Any]]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * float(p_values[idx])
        running_max = max(running_max, min(1.0, scaled))
        adj[idx] = running_max
    return [
        {"raw_p": round(float(p_values[i]), 6), "holm_adjusted_p": round(adj[i], 6), "significant_0_05": bool(adj[i] < alpha)}
        for i in range(m)
    ]


def paired_seed_statistics(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Mean, Std, Paired Delta, Cohen's d, paired t-test, Wilcoxon p, & 95% Bootstrap CI."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    diff = a - b
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    # Pre-rounded 4-decimal inputs can produce quantization jitter (~1e-4); avoid dividing by ~0 std
    is_const_delta = std_d < 5e-4 and abs(mean_d) >= 5e-4
    cohen_d: Optional[float] = None if is_const_delta else round((mean_d / std_d) if std_d > 1e-12 else 0.0, 4)

    if not is_const_delta and std_d > 1e-12 and len(diff) > 1:
        _, t_p = stats.ttest_rel(a, b)
        t_p_val = float(t_p)
    else:
        t_p_val = 1.0 if abs(mean_d) < 5e-4 else 0.0

    try:
        if np.any(diff != 0):
            _, w_p = stats.wilcoxon(diff, zero_method="wilcox")
            w_p_val = float(w_p)
        else:
            w_p_val = 1.0
    except Exception:
        w_p_val = t_p_val

    rng = np.random.default_rng(seed)
    boot_means = []
    n = len(diff)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means.append(float(np.mean(diff[idx])))
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    return {
        "a_mean": round(float(np.mean(a)), 4),
        "a_std": round(float(np.std(a, ddof=1)) if n > 1 else 0.0, 4),
        "b_mean": round(float(np.mean(b)), 4),
        "b_std": round(float(np.std(b, ddof=1)) if n > 1 else 0.0, 4),
        "paired_delta_mean": round(mean_d, 4),
        "delta_std": round(std_d, 4),
        "cohen_d": cohen_d,
        "bootstrap_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "paired_t_p": round(t_p_val, 6),
        "wilcoxon_p": round(w_p_val, 6),
    }


def clustered_paired_bootstrap(
    cluster_ids: Sequence[Any],
    metric_fn: Callable[[List[int]], Tuple[float, float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Clustered block bootstrap resampling independent clusters with replacement.

    Avoids pseudo-replication by never treating intra-event or intra-article items as independent.
    Returns 95% CIs for Metric(A), Metric(B), paired Delta(A - B), and two-sided bootstrap p-value.
    """
    by_cluster: Dict[Any, List[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        by_cluster[cid].append(idx)
    uniq_clusters = sorted(by_cluster.keys(), key=str)
    m = len(uniq_clusters)

    obs_a, obs_b = metric_fn(list(range(len(cluster_ids))))
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    boot_a: List[float] = []
    boot_b: List[float] = []
    boot_d: List[float] = []
    for _ in range(n_boot):
        sampled = rng.integers(0, m, size=m)
        idxs: List[int] = []
        for s in sampled:
            idxs.extend(by_cluster[uniq_clusters[int(s)]])
        va, vb = metric_fn(idxs)
        boot_a.append(va)
        boot_b.append(vb)
        boot_d.append(va - vb)

    ci_lo, ci_hi = float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))
    # Two-sided empirical bootstrap p-value testing H0: delta == 0
    ge0 = sum(1 for d in boot_d if d >= 0.0) / n_boot
    le0 = sum(1 for d in boot_d if d <= 0.0) / n_boot
    p_boot = min(1.0, 2.0 * min(ge0, le0))

    return {
        "num_independent_clusters": m,
        "num_raw_items": len(cluster_ids),
        "obs_a": round(float(obs_a), 4),
        "obs_b": round(float(obs_b), 4),
        "obs_delta": round(float(obs_diff), 4),
        "delta_std_boot": round(float(np.std(boot_d, ddof=1)), 4),
        "delta_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "standardized_effect_d_boot": round(obs_diff / max(float(np.std(boot_d, ddof=1)), 1e-9), 4),
        "bootstrap_p_value": round(float(p_boot), 6),
    }


def _audit_real_consensus_24_events() -> Dict[str, Any]:
    with open("research/datasets/consensus_real_curated.json", "r", encoding="utf-8") as f:
        items = json.load(f)
    for ev in items:
        if isinstance(ev.get("timestamp"), str):
            ev["timestamp"] = datetime.fromisoformat(ev["timestamp"].replace("Z", "+00:00")).replace(tzinfo=None)

    y_true = [it["ground_truth_consensus"] for it in items]
    preds_map = {
        "majority_voting": [p.predicted_label for p in run_majority_voting(items)],
        "confidence_weighted": [p.predicted_label for p in run_confidence_weighted_voting(items)],
        "dawid_skene": [p.predicted_label for p in run_dawid_skene(items)],
        "truthfinder": [p.predicted_label for p in run_truthfinder(items)],
        "crh": [p.predicted_label for p in run_crh(items)],
        "sacred_consensus_v1": [p.predicted_label for p in run_sacred_consensus_v1(items)[0]],
        "sacred_consensus_v2": [p.predicted_label for p in run_sacred_consensus_v2(items)[0]],
    }

    baselines = ("majority_voting", "confidence_weighted", "dawid_skene", "truthfinder", "crh")
    mcnemar_rows = {}
    raw_ps = []
    for b in baselines:
        mc = exact_mcnemar_test(y_true, preds_map["sacred_consensus_v1"], preds_map[b])
        boot = clustered_paired_bootstrap(
            list(range(len(items))),
            lambda idxs, bn=b: (
                sum(1 for i in idxs if preds_map["sacred_consensus_v1"][i] == y_true[i]) / len(idxs),
                sum(1 for i in idxs if preds_map[bn][i] == y_true[i]) / len(idxs),
            ),
            n_boot=2000,
        )
        mcnemar_rows[b] = {"mcnemar": mc, "paired_bootstrap": boot}
        raw_ps.append(mc["exact_p_value"])

    holm = holm_bonferroni(raw_ps)
    for b, h in zip(baselines, holm):
        mcnemar_rows[b]["holm_correction"] = h

    return {
        "independent_unit": "1 (event_id, entity_id) event cluster (N=24)",
        "sc_v1_vs_baselines": mcnemar_rows,
    }


def _audit_multiseed_regimes_10seeds() -> Dict[str, Any]:
    regimes = ("syndicated_duplication", "correlated_faction", "truthful_minority", "adversarial_sensationalist", "genuine_mixed_disagreement")
    baselines = ("majority_voting", "confidence_weighted", "dawid_skene", "truthfinder", "crh")
    out: Dict[str, Any] = {}

    for reg in regimes:
        acc_by_m: Dict[str, List[float]] = defaultdict(list)
        f1_by_m: Dict[str, List[float]] = defaultdict(list)
        for sd in TEN_SEEDS:
            stream = generate_regime_stream(reg, seed=sd, n_events=36, warmup_events=8, missing_prob=0.20)
            runners = {
                "majority_voting": run_majority_voting(stream),
                "confidence_weighted": run_confidence_weighted_voting(stream),
                "dawid_skene": run_dawid_skene(stream),
                "truthfinder": run_truthfinder(stream),
                "crh": run_crh(stream),
                "sacred_consensus_v1": run_sacred_consensus_v1(stream)[0],
                "sacred_consensus_v2": run_sacred_consensus_v2(stream)[0],
            }
            for m, pr in runners.items():
                ev = evaluate_method_on_stream(stream, pr)
                acc_by_m[m].append(ev["accuracy"])
                f1_by_m[m].append(ev["macro_f1"])

        target_sc = "sacred_consensus_v2" if reg == "genuine_mixed_disagreement" else "sacred_consensus_v1"
        comps: Dict[str, Any] = {}
        raw_ps = []
        for b in baselines:
            st_acc = paired_seed_statistics(acc_by_m[target_sc], acc_by_m[b])
            st_f1 = paired_seed_statistics(f1_by_m[target_sc], f1_by_m[b])
            comps[b] = {"accuracy": st_acc, "macro_f1": st_f1}
            raw_ps.append(st_acc["wilcoxon_p"])
        holm = holm_bonferroni(raw_ps)
        for b, h in zip(baselines, holm):
            comps[b]["holm_accuracy"] = h

        out[reg] = {
            "evaluated_sc_variant": target_sc,
            "independent_unit": f"Independent simulated 36-event run per seed (K={len(TEN_SEEDS)} seeds)",
            "comparisons": comps,
        }
    return out


def _audit_component_ablations_10seeds() -> Dict[str, Any]:
    variants = (
        "no_adaptive_trust", "no_ema_evolution", "no_outlet_dedup", "no_syndication_det",
        "no_confidence_weight", "no_disagreement_entropy", "no_quarantine", "no_recovery",
    )
    streams = [build_unified_evaluation_stream(sd, n_events=55, num_outlets=10)[0] for sd in TEN_SEEDS]
    comp_acc: List[float] = []
    comp_f1: List[float] = []
    for st in streams:
        m = run_configured_sacred_consensus(st, variant="complete")["metrics"]
        comp_acc.append(m["accuracy"])
        comp_f1.append(m["macro_f1"])

    results: Dict[str, Any] = {}
    raw_ps = []
    for var in variants:
        v_acc: List[float] = []
        v_f1: List[float] = []
        for st in streams:
            m = run_configured_sacred_consensus(st, variant=var)["metrics"]
            v_acc.append(m["accuracy"])
            v_f1.append(m["macro_f1"])
        st_acc = paired_seed_statistics(comp_acc, v_acc)
        st_f1 = paired_seed_statistics(comp_f1, v_f1)
        results[var] = {"accuracy_complete_minus_ablated": st_acc, "macro_f1_complete_minus_ablated": st_f1}
        raw_ps.append(st_acc["wilcoxon_p"])

    holm = holm_bonferroni(raw_ps)
    for var, h in zip(variants, holm):
        results[var]["holm_accuracy"] = h

    return {
        "independent_unit": f"Independent 55-event chronological stream per seed (K={len(TEN_SEEDS)} held-out seeds)",
        "ablations_vs_complete": results,
    }


def _audit_clustering_event_clustered() -> Dict[str, Any]:
    with open("research/configs/clustering_benchmark_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(cfg["gold_dataset_path"], "r", encoding="utf-8") as f:
        records = [json.loads(l) for l in f if l.strip()]

    dev_eids = set(cfg["split"]["dev_event_ids"])
    test_recs = [r for r in records if r["gold_event_id"] not in dev_eids]
    texts = [r["cleaned_text"] for r in test_recs]
    ts = [_parse_ts(r.get("published_at")) for r in test_recs]
    y_true = [r["gold_event_id"] for r in test_recs]
    emb = encode_tfidf(texts, cfg["encoders"]["tfidf"])

    pred_inc = run_incremental_clustering(emb, texts, ts, sim_threshold=0.20, temporal_mode="adaptive")
    pred_agg = run_agglomerative(emb, texts, ts, distance_threshold=0.85, temporal_mode="adaptive")
    pred_umap = run_umap_hdbscan(emb, seed=42, n_neighbors=5, n_components=5, min_cluster_size=3)

    def _b3_pair(preds_a, preds_b, idxs: List[int]) -> Tuple[float, float]:
        # Make resampled gold event IDs unique across cluster draws? Wait: preserve identical labels per cluster draw
        gt_sub = [y_true[i] for i in idxs]
        _, _, f1_a = compute_bcubed_metrics(gt_sub, [preds_a[i] for i in idxs])
        _, _, f1_b = compute_bcubed_metrics(gt_sub, [preds_b[i] for i in idxs])
        return f1_a, f1_b

    comp_umap = clustered_paired_bootstrap(y_true, lambda idxs: _b3_pair(pred_inc, pred_umap, idxs), n_boot=2000)
    comp_agg = clustered_paired_bootstrap(y_true, lambda idxs: _b3_pair(pred_inc, pred_agg, idxs), n_boot=2000)
    holm = holm_bonferroni([comp_umap["bootstrap_p_value"], comp_agg["bootstrap_p_value"]])

    return {
        "independent_unit": f"Gold events in held-out split ({len(set(y_true))} events, {len(test_recs)} articles)",
        "incremental_adaptive_vs_umap_hdbscan_bcubed_f1": {**comp_umap, "holm": holm[0]},
        "incremental_adaptive_vs_agglomerative_bcubed_f1": {**comp_agg, "holm": holm[1]},
    }


def _audit_entities_and_impact_clustered() -> Dict[str, Any]:
    # 1. Entity extraction: dict_only vs dict_unguarded (28 independent articles, 141 mentions)
    with open("research_dataset/annotations/entity_benchmark_gold.jsonl", "r", encoding="utf-8") as f:
        ent_recs = [json.loads(l) for l in f if l.strip()]
    alias_map, id_to_name, id_to_type = load_dictionary_index()
    matcher = compile_alias_matcher(alias_map)

    p_guarded = [predict_for_document(r["cleaned_text"], "dict_only", alias_map, id_to_name, id_to_type, matcher) for r in ent_recs]
    p_unguarded = [predict_for_document(r["cleaned_text"], "dict_unguarded", alias_map, id_to_name, id_to_type, matcher) for r in ent_recs]

    # Article-level exact entity-set correctness & article-clustered Micro-F1 bootstrap
    def _ent_f1_pair(idxs: List[int]) -> Tuple[float, float]:
        r_sub = [ent_recs[i] for i in idxs]
        e1 = eval_entity_preds(r_sub, [p_guarded[i] for i in idxs], ["code_mixed", "ambiguous_alias"])
        e2 = eval_entity_preds(r_sub, [p_unguarded[i] for i in idxs], ["code_mixed", "ambiguous_alias"])
        return e1["micro"]["f1"], e2["micro"]["f1"]

    ent_boot = clustered_paired_bootstrap(
        [r["record_id"] for r in ent_recs],
        _ent_f1_pair,
        n_boot=2000,
    )
    # Article-level perfect-set match McNemar
    doc_gt_ok = [True for _ in ent_recs]
    doc_g_match = [eval_entity_preds([r], [pg], ["code_mixed"])["micro"]["fp"] == 0 for r, pg in zip(ent_recs, p_guarded)]
    doc_u_match = [eval_entity_preds([r], [pu], ["code_mixed"])["micro"]["fp"] == 0 for r, pu in zip(ent_recs, p_unguarded)]
    ent_mcnemar = exact_mcnemar_test(doc_gt_ok, doc_g_match, doc_u_match)

    # 2. Impact 4-class classification (28 test pairs across 22 source_article_id clusters)
    with open("research_dataset/annotations/impact_4class_gold.jsonl", "r", encoding="utf-8") as f:
        imp_all = [json.loads(l) for l in f if l.strip()]
    tr_ex = [r for r in imp_all if r["split"] == "train"]
    dv_ex = [r for r in imp_all if r["split"] == "dev"]
    ts_ex = [r for r in imp_all if r["split"] == "test"]
    y_ts = [r["ground_truth_label"] for r in ts_ex]

    lex_win = [p["impact_label"] for p in predict_lexicon_rule(ts_ex, context_mode="window", mixed_min_polarity=0.4, mixed_balance_ratio=0.3, neutral_margin=0.3)]
    lex_full = [p["impact_label"] for p in predict_lexicon_rule(ts_ex, context_mode="full", mixed_min_polarity=0.4, mixed_balance_ratio=0.3, neutral_margin=0.3)]
    sup_full = [p["impact_label"] for p in run_supervised_tfidf_logreg(tr_ex, dv_ex, ts_ex, context_mode="full")[0]]
    sup_win = [p["impact_label"] for p in run_supervised_tfidf_logreg(tr_ex, dv_ex, ts_ex, context_mode="window")[0]]

    ts_clusters = [r["source_article_id"] for r in ts_ex]
    imp_comps = {}
    imp_ps = []
    for name, alt_preds in (("lexicon_entity_vs_full", lex_full), ("lexicon_entity_vs_sup_full", sup_full), ("lexicon_entity_vs_sup_entity", sup_win)):
        mc = exact_mcnemar_test(y_ts, lex_win, alt_preds)
        boot = clustered_paired_bootstrap(
            ts_clusters,
            lambda idxs, ap=alt_preds: (
                impact_cls_metrics([y_ts[i] for i in idxs], [lex_win[i] for i in idxs])["macro_f1"],
                impact_cls_metrics([y_ts[i] for i in idxs], [ap[i] for i in idxs])["macro_f1"],
            ),
            n_boot=2000,
        )
        imp_comps[name] = {"mcnemar_item_level": mc, "article_clustered_bootstrap_macro_f1": boot}
        imp_ps.append(boot["bootstrap_p_value"])

    for (name, _), h in zip(imp_comps.items(), holm_bonferroni(imp_ps)):
        imp_comps[name]["holm_clustered"] = h

    return {
        "entity_extraction": {
            "independent_unit": f"Distinct articles (N={len(ent_recs)})",
            "dict_guarded_vs_unguarded_f1_boot": ent_boot,
            "zero_fp_doc_mcnemar": ent_mcnemar,
        },
        "impact_classification": {
            "independent_unit": f"Distinct source_article_id clusters ({len(set(ts_clusters))} clusters, {len(ts_ex)} test items)",
            "comparisons": imp_comps,
        },
    }


def _audit_e2e_error_propagation() -> Dict[str, Any]:
    with open("research/configs/error_propagation_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    records = _load_gold_articles(cfg["gold_dataset_path"])
    alias_map, id_to_name, _ = load_dictionary_index(cfg["entity_dict_path"])
    matcher = compile_alias_matcher(alias_map)
    with open(cfg["entity_dict_path"], "r", encoding="utf-8") as f:
        aliases_by_name = {item["canonical_name"]: item["aliases"] for item in json.load(f)}

    texts = [r["cleaned_text"] for r in records]
    ts_list = [_parse_ts(r.get("published_at")) for r in records]
    emb = encode_tfidf(texts, cfg["clustering"]["tfidf"])
    pred_cids = run_incremental_clustering(emb, texts, ts_list, sim_threshold=0.20, temporal_mode="adaptive")
    pred_ents = [{id_to_name[eid] for eid in extract_dict_entities_from_text(r["cleaned_text"], alias_map, compiled_matcher=matcher)} for r in records]

    conds = {}
    for c in ("A_oracle_all", "B_pred_clusters", "C_pred_entities", "D_pred_impact", "E_full_predicted"):
        conds[c] = run_condition(c, records, pred_cids, pred_ents, id_to_name, aliases_by_name, cfg["impact_classifier"])

    tgt_keys = sorted(conds["A_oracle_all"]["per_target"].keys())
    y_gold = [conds["A_oracle_all"]["per_target"][k]["gold"] for k in tgt_keys]
    pred_a = [conds["A_oracle_all"]["per_target"][k]["pred"] for k in tgt_keys]

    # Note: 24 targets share 12 gold events! Event-clustered bootstrap over event_ids gives true cluster-level variance
    ev_clusters = [k[0] for k in tgt_keys]
    out = {}
    raw_ps = []
    for c in ("B_pred_clusters", "C_pred_entities", "D_pred_impact", "E_full_predicted"):
        pred_c = [conds[c]["per_target"][k]["pred"] for k in tgt_keys]
        mc = exact_mcnemar_test(y_gold, pred_a, pred_c)
        boot = clustered_paired_bootstrap(
            ev_clusters,
            lambda idxs, pc=pred_c: (
                sum(1 for i in idxs if pred_a[i] == y_gold[i]) / len(idxs),
                sum(1 for i in idxs if pc[i] == y_gold[i]) / len(idxs),
            ),
            n_boot=2000,
        )
        out[c] = {"mcnemar_target_level_uncorrected": mc, "event_clustered_recall_boot": boot}
        raw_ps.append(boot["bootstrap_p_value"])

    for c, h in zip(("B_pred_clusters", "C_pred_entities", "D_pred_impact", "E_full_predicted"), holm_bonferroni(raw_ps)):
        out[c]["holm_clustered"] = h

    return {
        "independent_unit": f"12 independent gold events ({len(tgt_keys)} nested (event, entity) targets)",
        "oracle_A_vs_conditions": out,
    }


def run_statistical_audit() -> Dict[str, Any]:
    """Execute complete statistical validation audit across all experiments."""
    set_global_seed(42)
    real_consensus = _audit_real_consensus_24_events()
    multiseed_regimes = _audit_multiseed_regimes_10seeds()
    ablations_10seeds = _audit_component_ablations_10seeds()
    clustering_audit = _audit_clustering_event_clustered()
    ent_imp_audit = _audit_entities_and_impact_clustered()
    e2e_audit = _audit_e2e_error_propagation()

    # Collect insignificant findings explicitly across all tracks
    insignificant_findings: List[str] = []
    for reg, rdata in multiseed_regimes.items():
        for b, c in rdata["comparisons"].items():
            if not c["holm_accuracy"]["significant_0_05"]:
                insignificant_findings.append(
                    f"10-Seed Regime `{reg}` (`{rdata['evaluated_sc_variant']}`) vs `{b}`: ΔAcc = {c['accuracy']['paired_delta_mean']:+.4f}, Holm p = {c['holm_accuracy']['holm_adjusted_p']}"
                )
    for b, d in real_consensus["sc_v1_vs_baselines"].items():
        if not d["holm_correction"]["significant_0_05"]:
            insignificant_findings.append(f"Real 24-Event SC-v1 vs `{b}`: McNemar Holm-adjusted p = {d['holm_correction']['holm_adjusted_p']}")
    for var, d in ablations_10seeds["ablations_vs_complete"].items():
        if not d["holm_accuracy"]["significant_0_05"]:
            insignificant_findings.append(f"10-Seed Ablation `{var}`: ΔAcc = {d['accuracy_complete_minus_ablated']['paired_delta_mean']:+.4f}, Holm p = {d['holm_accuracy']['holm_adjusted_p']}")
    for ck in ("incremental_adaptive_vs_umap_hdbscan_bcubed_f1", "incremental_adaptive_vs_agglomerative_bcubed_f1"):
        cv = clustering_audit[ck]
        if not cv["holm"]["significant_0_05"]:
            insignificant_findings.append(f"Clustering `{ck}`: Event-Clustered ΔB3-F1 = {cv['obs_delta']:+.4f}, Holm p = {cv['holm']['holm_adjusted_p']}")
    for nm, d in ent_imp_audit["impact_classification"]["comparisons"].items():
        if not d["holm_clustered"]["significant_0_05"]:
            insignificant_findings.append(f"Impact `{nm}`: Clustered ΔMacro-F1 = {d['article_clustered_bootstrap_macro_f1']['obs_delta']:+.4f}, Holm p = {d['holm_clustered']['holm_adjusted_p']}")
    if ent_imp_audit["entity_extraction"]["zero_fp_doc_mcnemar"]["exact_p_value"] >= 0.05:
        insignificant_findings.append(
            f"Entity Guarded vs Unguarded: exact McNemar p = {ent_imp_audit['entity_extraction']['zero_fp_doc_mcnemar']['exact_p_value']} (only {ent_imp_audit['entity_extraction']['zero_fp_doc_mcnemar']['discordant_pairs']} discordant articles)"
        )
    for cond, ev_v in e2e_audit["oracle_A_vs_conditions"].items():
        if not ev_v["holm_clustered"]["significant_0_05"]:
            insignificant_findings.append(f"Error Propagation `A_oracle` vs `{cond}`: Event-Clustered ΔRecall = {ev_v['event_clustered_recall_boot']['obs_delta']:+.4f}, Holm p = {ev_v['holm_clustered']['holm_adjusted_p']}")

    repro_manifest = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "seed": 42,
        "multi_seed_list": TEN_SEEDS,
        "bootstrap_resamples": 2000,
        "family_wise_correction": "Holm-Bonferroni step-down (alpha=0.05)",
    }

    return {
        "reproducibility_manifest": repro_manifest,
        "consensus_real_24_events": real_consensus,
        "consensus_10seed_regimes": multiseed_regimes,
        "component_ablations_10seeds": ablations_10seeds,
        "clustering_event_clustered": clustering_audit,
        "entities_and_impact_clustered": ent_imp_audit,
        "error_propagation_event_clustered": e2e_audit,
        "statistically_insignificant_findings": insignificant_findings,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    rep = report["reproducibility_manifest"]
    lines = [
        "# Statistical Validation Audit Report",
        "",
        f"- **Reproducibility:** Python `{rep['python_version']}` | NumPy `{rep['numpy_version']}` | Platform `{rep['platform']}` | Seeds `{rep['multi_seed_list']}` | Bootstrap `B={rep['bootstrap_resamples']}` | Correction: `{rep['family_wise_correction']}`",
        "",
        "## 1. Independent Experimental Units & Anti-Pseudo-Replication Design",
        "",
        f"- **Multi-Seed Truth Discovery & Ablation Streams:** `{report['consensus_10seed_regimes']['syndicated_duplication']['independent_unit']}` (events within a single stream share temporal trust state and are NEVER treated as independent i.i.d. points).",
        f"- **Real Consensus Benchmark:** `{report['consensus_real_24_events']['independent_unit']}`.",
        f"- **Event Clustering Benchmark:** `{report['clustering_event_clustered']['independent_unit']}` (block-bootstrapped by whole event clusters).",
        f"- **Entity & Impact Benchmarks:** `{report['entities_and_impact_clustered']['entity_extraction']['independent_unit']}` & `{report['entities_and_impact_clustered']['impact_classification']['independent_unit']}`.",
        f"- **Error Propagation Benchmark:** `{report['error_propagation_event_clustered']['independent_unit']}`.",
        "",
        "## 2. Multi-Seed Truth Discovery vs. Sacred Consensus (`K = 10` Independent Seeds)",
        "",
        "| Regime (Evaluated SC) | Baseline | SC Mean±Std | Base Mean±Std | Paired Δ Acc | 95% Boot CI | Cohen's d | Wilcoxon p | Holm Adj p | Sig? |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for reg, rdata in report["consensus_10seed_regimes"].items():
        sc_lbl = rdata["evaluated_sc_variant"]
        for b, c in rdata["comparisons"].items():
            ac = c["accuracy"]
            h = c["holm_accuracy"]
            d_str = f"{ac['cohen_d']:+.2f}" if ac["cohen_d"] is not None else "const Δ (σ≈0)"
            lines.append(
                f"| `{reg}` (`{sc_lbl}`) | `{b}` | {ac['a_mean']:.3f}±{ac['a_std']:.3f} | {ac['b_mean']:.3f}±{ac['b_std']:.3f} | "
                f"{ac['paired_delta_mean']:+.3f} | {ac['bootstrap_ci_95']} | {d_str} | "
                f"{ac['wilcoxon_p']:.4f} | {h['holm_adjusted_p']:.4f} | {'YES' if h['significant_0_05'] else 'no'} |"
            )

    lines.extend([
        "",
        "## 3. Leave-One-Out Component Ablations (`K = 10` Held-Out Seeds)",
        "",
        "| Ablation (`complete - ablated`) | Complete±Std | Ablated±Std | Δ Acc | 95% Boot CI | Cohen's d | Wilcoxon p | Holm Adj p | Sig? |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|",
    ])
    for var, d in report["component_ablations_10seeds"]["ablations_vs_complete"].items():
        ac = d["accuracy_complete_minus_ablated"]
        h = d["holm_accuracy"]
        d_str = f"{ac['cohen_d']:+.2f}" if ac["cohen_d"] is not None else "const Δ (σ≈0)"
        lines.append(
            f"| `{var}` | {ac['a_mean']:.3f}±{ac['a_std']:.3f} | {ac['b_mean']:.3f}±{ac['b_std']:.3f} | "
            f"{ac['paired_delta_mean']:+.3f} | {ac['bootstrap_ci_95']} | {d_str} | "
            f"{ac['wilcoxon_p']:.4f} | {h['holm_adjusted_p']:.4f} | {'YES' if h['significant_0_05'] else 'no'} |"
        )

    lines.extend(["", "## 4. Real 24-Event Consensus McNemar's Tests (`SC-v1` vs. Baselines)", ""])
    lines.append("| Baseline | SC-v1 Only Right (b) | Base Only Right (c) | Exact McNemar p | Cohen's g | Holm Adj p | 95% Event Boot Δ CI | Sig? |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|")
    for b, d in report["consensus_real_24_events"]["sc_v1_vs_baselines"].items():
        mc = d["mcnemar"]
        hc = d["holm_correction"]
        pb = d["paired_bootstrap"]
        lines.append(
            f"| `{b}` | {mc['a_only_correct_b']} | {mc['b_only_correct_c']} | {mc['exact_p_value']:.4f} | "
            f"{mc['cohen_g']:.3f} | {hc['holm_adjusted_p']:.4f} | {pb['delta_ci_95']} | {'YES' if hc['significant_0_05'] else 'no'} |"
        )

    lines.extend(["", "## 5. Clustered Resampling Audits: Clustering, Entities, Impact & Error Propagation", ""])
    cl = report["clustering_event_clustered"]
    for ck in ("incremental_adaptive_vs_umap_hdbscan_bcubed_f1", "incremental_adaptive_vs_agglomerative_bcubed_f1"):
        v = cl[ck]
        lines.append(f"- **Clustering `{ck}`** ({v['num_independent_clusters']} events): ΔB3-F1 = `{v['obs_delta']:+.4f}`, 95% Cluster Boot CI `{v['delta_ci_95']}`, Holm p = `{v['holm']['holm_adjusted_p']:.4f}` (Sig={v['holm']['significant_0_05']})")

    ei = report["entities_and_impact_clustered"]
    eb = ei["entity_extraction"]["dict_guarded_vs_unguarded_f1_boot"]
    em = ei["entity_extraction"]["zero_fp_doc_mcnemar"]
    lines.append(f"- **Entities Guarded vs Unguarded** ({eb['num_independent_clusters']} articles): ΔF1 = `{eb['obs_delta']:+.4f}`, 95% Boot CI `{eb['delta_ci_95']}`, Exact McNemar p = `{em['exact_p_value']:.4f}` (b={em['a_only_correct_b']}, c={em['b_only_correct_c']})")

    for nm, v in ei["impact_classification"]["comparisons"].items():
        bt = v["article_clustered_bootstrap_macro_f1"]
        lines.append(f"- **Impact `{nm}`** ({bt['num_independent_clusters']} article clusters): ΔMacro-F1 = `{bt['obs_delta']:+.4f}`, 95% Cluster Boot CI `{bt['delta_ci_95']}`, Exact McNemar p = `{v['mcnemar_item_level']['exact_p_value']:.4f}`, Holm p = `{v['holm_clustered']['holm_adjusted_p']:.4f}` (Sig={v['holm_clustered']['significant_0_05']})")

    for cond, v in report["error_propagation_event_clustered"]["oracle_A_vs_conditions"].items():
        bt = v["event_clustered_recall_boot"]
        lines.append(f"- **Error Propagation `A_oracle` vs `{cond}`** ({bt['num_independent_clusters']} events): ΔRecall = `{bt['obs_delta']:+.4f}`, 95% Event Boot CI `{bt['delta_ci_95']}`, Holm p = `{v['holm_clustered']['holm_adjusted_p']:.4f}` (Sig={v['holm_clustered']['significant_0_05']})")

    lines.extend(["", "## 6. Explicitly Identified Statistically Insignificant / Underpowered Findings", ""])
    for item in report["statistically_insignificant_findings"]:
        lines.append(f"- {item}")

    return "\n".join(lines) + "\n"


def main() -> None:
    report = run_statistical_audit()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "statistical_validation_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    md = render_markdown_report(report)
    with open(RESULTS_DIR / "statistical_validation_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
