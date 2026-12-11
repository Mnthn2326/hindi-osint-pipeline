"""End-to-end error propagation analysis for Sacred Consensus across upstream modules.

Compares identically formatted consensus pipelines on 30 real Hindi/code-mixed articles (12 events, 24 targets):
- A  (`A_oracle_all`):         Oracle clusters + oracle entities + oracle impacts (uses predicted syndication & EMA trust)
- A0 (`A0_oracle_no_dedup`):    Oracle A without syndication deduplication (isolates duplicate detection effect)
- B  (`B_pred_clusters`):       Predicted clusters + oracle entities + oracle impacts (clustering error propagation)
- C  (`C_pred_entities`):       Oracle clusters + predicted entities + oracle impacts (NER/dict & resolution propagation)
- D  (`D_pred_impact`):         Oracle clusters + oracle entities + predicted impacts (impact classification propagation)
- E  (`E_full_predicted`):      Full predicted pipeline (deployable system; no oracle substitutions)

Usage:
    python -m research.experiments.error_propagation
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from consensus.aggregate import (
    DEFAULT_TRUST,
    EMA_ALPHA,
    aggregate_events_chronologically,
    collapse_outlet_claims,
    compute_sacred_consensus,
)
from entities.extract import compile_alias_matcher, extract_dict_entities_from_text
from research.experiments.benchmark_clustering import (
    _parse_ts,
    encode_tfidf,
    evaluate_clustering,
    run_incremental_clustering,
)
from research.experiments.benchmark_entities import load_dictionary_index
from research.experiments.benchmark_impact import predict_lexicon_rule
from reproducibility import set_global_seed

DEFAULT_CONFIG_PATH = os.path.join("research", "configs", "error_propagation_config.json")
RESULTS_DIR = Path("research") / "results"
CLASSES_4 = ("positive", "negative", "neutral", "mixed")


def _load_gold_articles(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _extract_gold_targets(records: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    targets: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in records:
        geid = rec["gold_event_id"]
        for imp in rec["annotated_impacts"]:
            cname = imp["canonical_name"]
            if (geid, cname) not in targets:
                targets[(geid, cname)] = {
                    "gold_event_id": geid,
                    "canonical_name": cname,
                    "gold_consensus": imp["gold_event_consensus"],
                    "aliases": imp["aliases"],
                    "in_dict": bool(imp["in_dict"]),
                }
    return targets


def run_condition(
    condition: str,
    records: Sequence[Mapping[str, Any]],
    pred_cluster_ids: Sequence[int],
    pred_entities_by_doc: Sequence[Set[str]],
    id_to_name: Mapping[int, str],
    aliases_by_name: Mapping[str, Sequence[str]],
    impact_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    """Execute one pipeline condition (A/A0/B/C/D/E) with explicit oracle/predicted substitution."""
    use_pred_clusters = condition in ("B_pred_clusters", "E_full_predicted")
    use_pred_entities = condition in ("C_pred_entities", "E_full_predicted")
    use_pred_impact = condition in ("D_pred_impact", "E_full_predicted")
    use_syndication = condition != "A0_oracle_no_dedup"
    use_adaptive_trust = True

    # Stable integer IDs for oracle events & canonical entity names
    gold_eids = sorted({r["gold_event_id"] for r in records})
    gold_eid_to_int = {g: i + 1 for i, g in enumerate(gold_eids)}
    int_to_gold_eid = {v: k for k, v in gold_eid_to_int.items()}

    all_cnames = sorted(
        {cname for ents in pred_entities_by_doc for cname in ents}
        | {imp["canonical_name"] for r in records for imp in r["annotated_impacts"]}
    )
    cname_to_int = {c: i + 1 for i, c in enumerate(all_cnames)}
    int_to_cname = {v: k for k, v in cname_to_int.items()}

    events_claims: Dict[int, Dict[int, List[Tuple[str, str, float, str]]]] = defaultdict(lambda: defaultdict(list))
    event_ts: Dict[int, datetime] = {}

    # Track component-level impact accuracy whenever oracle entities exist alongside predicted impacts
    imp_y_true: List[str] = []
    imp_y_pred: List[str] = []
    doc_to_cid: List[int] = []

    for idx, rec in enumerate(records):
        cid = int(pred_cluster_ids[idx]) if use_pred_clusters else gold_eid_to_int[rec["gold_event_id"]]
        doc_to_cid.append(cid)
        ts = _parse_ts(rec.get("published_at")) or datetime(2026, 12, 1)
        if cid not in event_ts or ts < event_ts[cid]:
            event_ts[cid] = ts

        gold_imp_map = {imp["canonical_name"]: imp for imp in rec["annotated_impacts"]}
        active_entities = set(pred_entities_by_doc[idx]) if use_pred_entities else set(gold_imp_map.keys())

        # Note: in Condition C/E with predicted clusters, if entity extraction runs per-article, only extracted
        # entities within an article (or across cluster articles in real pipeline) attach; here we follow per-article
        # linking (post_id precision), preventing cross-article event-level entity hallucination!
        for cname in sorted(active_entities):
            kid = cname_to_int[cname]
            g_imp = gold_imp_map.get(cname)

            if use_pred_impact:
                aliases = aliases_by_name.get(cname, (g_imp["aliases"] if g_imp else [cname]))
                pred_out = predict_lexicon_rule(
                    [{"text": rec["cleaned_text"], "canonical_name": cname, "aliases": aliases}],
                    context_mode=impact_cfg.get("context_mode", "window"),
                    mixed_min_polarity=float(impact_cfg.get("mixed_min_polarity", 0.4)),
                    mixed_balance_ratio=float(impact_cfg.get("mixed_balance_ratio", 0.3)),
                    neutral_margin=float(impact_cfg.get("neutral_margin", 0.3)),
                )[0]
                lbl = pred_out["impact_label"]
                conf = float(pred_out["confidence"])
                if g_imp is not None:
                    imp_y_true.append(g_imp["gold_impact_label"])
                    imp_y_pred.append(lbl)
            else:
                if g_imp is not None:
                    lbl = g_imp["gold_impact_label"]
                    conf = float(g_imp["gold_impact_confidence"])
                else:
                    # Predicted spurious entity absent from Oracle impacts defaults to neutral observation
                    lbl = "neutral"
                    conf = 0.50

            events_claims[cid][kid].append((rec["outlet"], lbl, conf, rec["cleaned_text"]))

    if use_syndication and use_adaptive_trust:
        res_list, trust_state = aggregate_events_chronologically(events_claims, event_timestamps=event_ts)
    else:
        # Sub-ablation A0 (Oracle without syndication dedup)
        trust_state = {}
        res_list = []
        for cid in sorted(events_claims.keys(), key=lambda e: (event_ts[e], e)):
            for kid in sorted(events_claims[cid].keys()):
                collapsed = collapse_outlet_claims(events_claims[cid][kid])
                lbls = [x[1] for x in collapsed]
                confs = [x[2] for x in collapsed]
                outlets = [x[0] for x in collapsed]
                ws = [float(trust_state.get(o, {}).get("trust", DEFAULT_TRUST)) for o in outlets]
                c_lbl, s_sc, dis = compute_sacred_consensus(lbls, confs, weights=ws, syndication_factors=None)
                from consensus.aggregate import EventConsensusResult
                res_list.append(EventConsensusResult(cid, kid, c_lbl, s_sc, dis, len(collapsed)))

    pred_by_cluster_entity = {
        (r.event_id, int_to_cname[r.entity_id]): r for r in res_list
    }

    # Map each gold_event_id to its plurality predicted cluster ID
    geid_to_aligned_cid: Dict[str, int] = {}
    if use_pred_clusters:
        by_geid_cids: Dict[str, Counter] = defaultdict(Counter)
        for rec, cid in zip(records, doc_to_cid):
            by_geid_cids[rec["gold_event_id"]][cid] += 1
        for geid, cnt in by_geid_cids.items():
            geid_to_aligned_cid[geid] = cnt.most_common(1)[0][0]
    else:
        for geid, cid in gold_eid_to_int.items():
            geid_to_aligned_cid[geid] = cid

    gold_targets = _extract_gold_targets(records)
    tp = 0
    wrong_label = 0
    missing_entity_fn = 0
    matched_true: List[str] = []
    matched_pred: List[str] = []
    consumed_pred_keys: Set[Tuple[int, str]] = set()
    per_target_outcomes: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for (geid, cname), tgt in gold_targets.items():
        aligned_cid = geid_to_aligned_cid[geid]
        key = (aligned_cid, cname)
        pred_rec = pred_by_cluster_entity.get(key)
        if pred_rec is None:
            missing_entity_fn += 1
            per_target_outcomes[(geid, cname)] = {
                "status": "missing_fn",
                "gold": tgt["gold_consensus"],
                "pred": None,
                "aligned_cid": aligned_cid,
            }
        else:
            consumed_pred_keys.add(key)
            matched_true.append(tgt["gold_consensus"])
            matched_pred.append(pred_rec.consensus_label)
            if pred_rec.consensus_label == tgt["gold_consensus"]:
                tp += 1
                st_str = "exact_hit"
            else:
                wrong_label += 1
                st_str = "wrong_label"
            per_target_outcomes[(geid, cname)] = {
                "status": st_str,
                "gold": tgt["gold_consensus"],
                "pred": pred_rec.consensus_label,
                "sacred_score": round(pred_rec.sacred_score, 4),
                "aligned_cid": aligned_cid,
            }

    total_preds = len(pred_by_cluster_entity)
    spurious_or_split_fp = total_preds - len(consumed_pred_keys)
    e2e_prec = tp / total_preds if total_preds > 0 else 0.0
    e2e_rec = tp / len(gold_targets) if gold_targets else 0.0
    e2e_f1 = (2 * e2e_prec * e2e_rec / (e2e_prec + e2e_rec)) if (e2e_prec + e2e_rec) > 0 else 0.0

    matched_acc = sum(1 for a, b in zip(matched_true, matched_pred) if a == b) / len(matched_true) if matched_true else 0.0
    f1s = []
    for c in CLASSES_4:
        c_tp = sum(1 for a, b in zip(matched_true, matched_pred) if a == c and b == c)
        c_fp = sum(1 for a, b in zip(matched_true, matched_pred) if a != c and b == c)
        c_fn = sum(1 for a, b in zip(matched_true, matched_pred) if a == c and b != c)
        pr = c_tp / (c_tp + c_fp) if (c_tp + c_fp) else 0.0
        rc = c_tp / (c_tp + c_fn) if (c_tp + c_fn) else 0.0
        f1s.append((2 * pr * rc / (pr + rc)) if (pr + rc) else 0.0)

    imp_acc = (
        round(sum(1 for a, b in zip(imp_y_true, imp_y_pred) if a == b) / len(imp_y_true), 4)
        if imp_y_true else None
    )

    return {
        "condition": condition,
        "num_gold_targets": len(gold_targets),
        "num_pred_pairs": total_preds,
        "exact_hits": tp,
        "wrong_label_errors": wrong_label,
        "missing_entity_fn": missing_entity_fn,
        "spurious_or_split_fp": spurious_or_split_fp,
        "e2e_precision": round(e2e_prec, 4),
        "e2e_recall": round(e2e_rec, 4),
        "e2e_f1": round(e2e_f1, 4),
        "matched_accuracy": round(matched_acc, 4),
        "matched_macro_f1": round(sum(f1s) / len(CLASSES_4), 4),
        "article_impact_accuracy": imp_acc,
        "trust_state": {o: round(float(s["trust"]), 4) for o, s in trust_state.items()},
        "per_target": per_target_outcomes,
        "doc_to_cid": doc_to_cid,
    }


def extract_cascading_failures(
    records: Sequence[Mapping[str, Any]],
    cond_results: Mapping[str, Dict[str, Any]],
    pred_cluster_ids: Sequence[int],
    pred_entities_by_doc: Sequence[Set[str]],
) -> List[Dict[str, Any]]:
    """Trace concrete examples of how upstream errors cascade into wrong/missing consensus."""
    traces: List[Dict[str, Any]] = []
    oracle_targets = cond_results["A_oracle_all"]["per_target"]

    # Check transitions A -> B (clustering), A -> C (entity), A -> D (impact), A -> E (joint)
    for (geid, cname), a_res in oracle_targets.items():
        b_res = cond_results["B_pred_clusters"]["per_target"][(geid, cname)]
        c_res = cond_results["C_pred_entities"]["per_target"][(geid, cname)]
        d_res = cond_results["D_pred_impact"]["per_target"][(geid, cname)]
        e_res = cond_results["E_full_predicted"]["per_target"][(geid, cname)]

        if a_res["status"] == "exact_hit" and (
            b_res["status"] != "exact_hit"
            or c_res["status"] != "exact_hit"
            or d_res["status"] != "exact_hit"
            or e_res["status"] != "exact_hit"
        ):
            ev_arts = [i for i, r in enumerate(records) if r["gold_event_id"] == geid]
            merged_with = sorted({
                records[j]["gold_event_id"]
                for j, cid in enumerate(pred_cluster_ids)
                if cid == b_res["aligned_cid"] and records[j]["gold_event_id"] != geid
            })
            traces.append({
                "gold_event_id": geid,
                "entity": cname,
                "gold_consensus": a_res["gold"],
                "oracle_A": a_res["pred"],
                "pred_clusters_B": b_res["status"] if b_res["pred"] is None else b_res["pred"],
                "pred_entities_C": c_res["status"] if c_res["pred"] is None else c_res["pred"],
                "pred_impact_D": d_res["pred"],
                "full_pred_E": e_res["status"] if e_res["pred"] is None else e_res["pred"],
                "merged_foreign_events": merged_with,
                "num_gold_articles": len(ev_arts),
                "sample_text": records[ev_arts[0]]["cleaned_text"][:140],
            })
    return traces


def generate_plots(
    cond_results: Mapping[str, Dict[str, Any]],
    error_attribution: Mapping[str, float],
    out_dir: Path = RESULTS_DIR,
) -> List[str]:
    """Plot A-E cascade degradation and per-stage error attribution."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # 1. A-E Consensus Performance Chart
    conds = list(cond_results.keys())
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    x = np.arange(len(conds))
    w = 0.20
    ax.bar(x - 1.5 * w, [cond_results[c]["e2e_precision"] for c in conds], w, label="E2E Precision")
    ax.bar(x - 0.5 * w, [cond_results[c]["e2e_recall"] for c in conds], w, label="E2E Recall")
    ax.bar(x + 0.5 * w, [cond_results[c]["e2e_f1"] for c in conds], w, label="E2E F1")
    ax.bar(x + 1.5 * w, [cond_results[c]["matched_accuracy"] for c in conds], w, label="Matched Label Acc")
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Upstream Error Propagation Across Oracle-Substituted Conditions (A–E)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p1 = out_dir / "error_propagation_conditions.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Marginal E2E F1 Drop Attribution by Error Source
    sources = list(error_attribution.keys())
    vals = [error_attribution[s] for s in sources]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#E0654F" if v > 0 else "#4F9E8F" for v in vals]
    ax.barh(sources, vals, color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("E2E Consensus F1 Loss vs. Oracle Condition A (Larger = Worse Impact)")
    ax.set_title("Attribution of Consensus Degradation by Upstream Error Source")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    p2 = out_dir / "error_propagation_attribution.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    return saved


def run_error_propagation(
    config_path: str = DEFAULT_CONFIG_PATH,
    generate_visuals: bool = True,
) -> Dict[str, Any]:
    """Run Conditions A-E end-to-end error propagation analysis on 30 real collected articles."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    records = _load_gold_articles(cfg["gold_dataset_path"])
    alias_map, id_to_name, _ = load_dictionary_index(cfg["entity_dict_path"])
    matcher = compile_alias_matcher(alias_map)

    with open(cfg["entity_dict_path"], "r", encoding="utf-8") as f:
        aliases_by_name = {item["canonical_name"]: item["aliases"] for item in json.load(f)}

    # Upstream Stage 1: Predicted Clustering
    texts = [r["cleaned_text"] for r in records]
    ts_list = [_parse_ts(r.get("published_at")) for r in records]
    gold_eids = [r["gold_event_id"] for r in records]
    emb = encode_tfidf(texts, cfg["clustering"]["tfidf"])
    pred_cids = run_incremental_clustering(
        emb,
        texts,
        ts_list,
        sim_threshold=float(cfg["clustering"]["sim_threshold"]),
        temporal_mode=cfg["clustering"]["temporal_mode"],
    )
    clustering_metrics = evaluate_clustering(gold_eids, pred_cids)

    # Upstream Stage 2: Predicted Entity Extraction & Resolution (dict_only)
    pred_entities_by_doc: List[Set[str]] = []
    ent_tp = ent_fp = ent_fn = oov_missed = 0
    for r in records:
        eids = extract_dict_entities_from_text(r["cleaned_text"], alias_map, compiled_matcher=matcher)
        pred_names = {id_to_name[eid] for eid in eids}
        pred_entities_by_doc.append(pred_names)

        gold_names = {imp["canonical_name"] for imp in r["annotated_impacts"]}
        ent_tp += len(gold_names & pred_names)
        ent_fp += len(pred_names - gold_names)
        ent_fn += len(gold_names - pred_names)
        oov_missed += sum(1 for imp in r["annotated_impacts"] if not imp["in_dict"] and imp["canonical_name"] not in pred_names)

    ep = ent_tp / (ent_tp + ent_fp) if (ent_tp + ent_fp) else 0.0
    er = ent_tp / (ent_tp + ent_fn) if (ent_tp + ent_fn) else 0.0
    entity_metrics = {
        "precision": round(ep, 4),
        "recall": round(er, 4),
        "f1": round((2 * ep * er / (ep + er)) if (ep + er) else 0.0, 4),
        "oov_misses": oov_missed,
        "fp_count": ent_fp,
    }

    # Evaluate Conditions A, A0, B, C, D, E
    cond_results: Dict[str, Dict[str, Any]] = {}
    for cond in cfg["conditions"]:
        cond_results[cond] = run_condition(
            cond,
            records,
            pred_cids,
            pred_entities_by_doc,
            id_to_name,
            aliases_by_name,
            cfg["impact_classifier"],
        )

    # Trust L1 drift vs Oracle Condition A
    oracle_trust = cond_results["A_oracle_all"]["trust_state"]
    for cond, res in cond_results.items():
        shared = set(oracle_trust.keys()) & set(res["trust_state"].keys())
        drift = (
            sum(abs(oracle_trust[o] - res["trust_state"][o]) for o in shared) / len(shared)
            if shared else 0.0
        )
        res["trust_mae_vs_oracle_A"] = round(drift, 4)

    # Isolate Marginal E2E F1 Degradation per Error Category relative to Oracle A
    f1_a = cond_results["A_oracle_all"]["e2e_f1"]
    error_attribution = {
        "Entity Extraction & Resolution (A -> C)": round(f1_a - cond_results["C_pred_entities"]["e2e_f1"], 4),
        "Impact Classification (A -> D)": round(f1_a - cond_results["D_pred_impact"]["e2e_f1"], 4),
        "Event Clustering (A -> B)": round(f1_a - cond_results["B_pred_clusters"]["e2e_f1"], 4),
        "Syndication / Duplicate Detection (A - A0)": round(cond_results["A0_oracle_no_dedup"]["e2e_f1"] - f1_a, 4),
        "Full Joint Pipeline Cascade (A -> E)": round(f1_a - cond_results["E_full_predicted"]["e2e_f1"], 4),
    }

    traces = extract_cascading_failures(records, cond_results, pred_cids, pred_entities_by_doc)
    plots = generate_plots(cond_results, error_attribution) if generate_visuals else []

    return {
        "experiment_name": cfg["experiment_name"],
        "oracle_substitution_notice": cfg["oracle_substitution_notice"],
        "dataset": {
            "num_real_articles": len(records),
            "num_gold_events": len(set(gold_eids)),
            "num_gold_consensus_targets": cond_results["A_oracle_all"]["num_gold_targets"],
        },
        "component_metrics": {
            "event_clustering": clustering_metrics,
            "entity_extraction": entity_metrics,
            "impact_classification_D": {"article_accuracy": cond_results["D_pred_impact"]["article_impact_accuracy"]},
        },
        "condition_results": {
            k: {m: v for m, v in r.items() if m not in ("per_target", "doc_to_cid")}
            for k, r in cond_results.items()
        },
        "error_attribution_f1_loss": error_attribution,
        "cascading_failure_traces": traces,
        "plots": plots,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    ds = report["dataset"]
    cm = report["component_metrics"]
    lines = [
        "# End-to-End Upstream Error Propagation Report",
        "",
        f"> **Oracle Substitution Disclosure:** {report['oracle_substitution_notice']}",
        "",
        f"- **Evaluation Corpus:** {ds['num_real_articles']} real Hindi/code-mixed news articles across {ds['num_gold_events']} gold events and {ds['num_gold_consensus_targets']} `(event, entity)` consensus targets.",
        f"- **Standalone Component Performance:** Clustering (`ARI={cm['event_clustering']['ari']:.4f}`, `B3-F1={cm['event_clustering']['bcubed_f1']:.4f}`, False Merges={cm['event_clustering']['false_merges']}, False Splits={cm['event_clustering']['false_splits']}) | Entities (`P={cm['entity_extraction']['precision']:.4f}`, `R={cm['entity_extraction']['recall']:.4f}`, `F1={cm['entity_extraction']['f1']:.4f}`, OOV misses={cm['entity_extraction']['oov_misses']}) | Impact (`Acc={cm['impact_classification_D']['article_accuracy']}`)",
        "",
        "## 1. Conditions A–E End-to-End Consensus Comparison",
        "",
        "| Condition | Clusters | Entities | Impacts | E2E Prec | E2E Rec | E2E F1 | Matched Acc | Matched Macro-F1 | Missing FN | Wrong Label | Spurious/Split FP | Trust MAE vs A |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels_map = {
        "A_oracle_all": ("Oracle", "Oracle", "Oracle"),
        "A0_oracle_no_dedup": ("Oracle", "Oracle", "Oracle (No Dedup)"),
        "B_pred_clusters": ("Predicted", "Oracle", "Oracle"),
        "C_pred_entities": ("Oracle", "Predicted", "Oracle"),
        "D_pred_impact": ("Oracle", "Oracle", "Predicted"),
        "E_full_predicted": ("Predicted", "Predicted", "Predicted (Deployable)"),
    }
    for cond, v in report["condition_results"].items():
        cl, en, im = labels_map.get(cond, ("?", "?", "?"))
        lines.append(
            f"| `{cond}` | {cl} | {en} | {im} | {v['e2e_precision']:.4f} | {v['e2e_recall']:.4f} | "
            f"{v['e2e_f1']:.4f} | {v['matched_accuracy']:.4f} | {v['matched_macro_f1']:.4f} | "
            f"{v['missing_entity_fn']} | {v['wrong_label_errors']} | {v['spurious_or_split_fp']} | {v['trust_mae_vs_oracle_A']:.4f} |"
        )

    lines.extend(["", "## 2. Error Source Attribution (F1 Drop Relative to Oracle A)", ""])
    for src, drop in report["error_attribution_f1_loss"].items():
        lines.append(f"- **{src}:** `{drop:+.4f}` E2E F1 change")

    lines.extend(["", "## 3. Concrete Examples of Cascading Upstream Failures", ""])
    for ex in report["cascading_failure_traces"][:10]:
        lines.append(
            f"- **`{ex['gold_event_id']}` / `{ex['entity']}`** (Gold: `{ex['gold_consensus']}`, `n={ex['num_gold_articles']}`): "
            f"Oracle A=`{ex['oracle_A']}` | B(cluster)=`{ex['pred_clusters_B']}` | C(ent)=`{ex['pred_entities_C']}` | "
            f"D(imp)=`{ex['pred_impact_D']}` | **Deployable E=`{ex['full_pred_E']}`** "
            f"(merged_with={ex['merged_foreign_events']}) — `{ex['sample_text']}`"
        )

    if report["plots"]:
        lines.extend(["", "## 4. Generated Visualizations", ""])
        for p in report["plots"]:
            lines.append(f"- `{p}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end error propagation analysis.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    report = run_error_propagation(config_path=args.config)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "error_propagation_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    md = render_markdown_report(report)
    with open(RESULTS_DIR / "error_propagation_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
