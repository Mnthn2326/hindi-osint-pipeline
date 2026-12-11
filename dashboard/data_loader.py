"""Data loading, provenance tagging, and analytical transformers for the Research Dashboard.

Separates data loading and transformation from Streamlit widgets so every loader,
metric aggregation, and provenance tag is deterministic and unit-testable without a UI server.
All benchmark metrics and case study outputs are loaded directly from repository artifacts.
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT_STR = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, _REPO_ROOT_STR)

from consensus.aggregate import (
    BRANCH_DEVIATION_THRESHOLD,
    compute_branch_deviation,
    is_outlier_branch,
    signed_impact,
)
from entities.extract import compile_alias_matcher, extract_dict_entities_from_text
from impact.evidence import extract_entity_context

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "research" / "results"
RESEARCH_DATASETS_DIR = REPO_ROOT / "research" / "datasets"
CORPUS_DIR = REPO_ROOT / "research_dataset"
ENTITY_DICT_PATH = REPO_ROOT / "entities" / "entity_dict.json"

IMPACT_LABELS: Tuple[str, ...] = ("positive", "negative", "neutral", "mixed")

COLORS: Dict[str, str] = {
    "positive": "#2E9E5B",
    "negative": "#E0654F",
    "neutral": "#9AA0AC",
    "mixed": "#E0A83F",
}

STATUS_COLORS: Dict[str, str] = {
    "ESCALATING": "#E0654F",
    "CONTESTED": "#E0A83F",
    "IMPROVING": "#2E9E5B",
    "STABLE": "#2F9E8F",
    "authenticated": "#2E9E5B",
    "watchlist": "#E0A83F",
    "blocked": "#E0654F",
}

SYNTHETIC_REGIMES: Tuple[str, ...] = (
    "syndicated_duplication",
    "correlated_faction",
    "truthful_minority",
    "adversarial_sensationalist",
    "sudden_corruption_recovery",
    "genuine_mixed_disagreement",
)


def _read_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_all_research_artifacts() -> Dict[str, Any]:
    """Load all verified research experiment and real case-study JSON outputs."""
    return {
        "case_studies": _read_json(RESULTS_DIR / "case_studies_results.json"),
        "consensus_benchmark": _read_json(RESULTS_DIR / "consensus_benchmark_results.json"),
        "adversarial_eval": _read_json(RESULTS_DIR / "adversarial_eval_results.json"),
        "ablation_sensitivity": _read_json(RESULTS_DIR / "ablation_sensitivity_results.json"),
        "clustering_benchmark": _read_json(RESULTS_DIR / "clustering_benchmark_results.json"),
        "entity_benchmark": _read_json(RESULTS_DIR / "entity_benchmark_results.json"),
        "impact_benchmark": _read_json(RESULTS_DIR / "impact_benchmark_results.json"),
        "error_propagation": _read_json(RESULTS_DIR / "error_propagation_results.json"),
        "statistical_validation": _read_json(RESULTS_DIR / "statistical_validation_results.json"),
        "real_curated_events": _read_json(RESEARCH_DATASETS_DIR / "consensus_real_curated.json"),
    }


def load_dataset_metadata() -> Dict[str, Any]:
    """Load real-world dataset collection manifest and statistics report."""
    return {
        "statistics_report": _read_json(CORPUS_DIR / "metadata" / "dataset_statistics_report.json"),
        "collection_manifest": _read_json(CORPUS_DIR / "metadata" / "collection_manifest.json"),
        "annotation_schema": _read_json(CORPUS_DIR / "annotations" / "annotation_schema.json"),
    }


def load_real_corpus_data() -> Dict[str, Any]:
    """Load collected real-world Hindi/code-mixed candidate events and articles."""
    events = _read_jsonl(CORPUS_DIR / "processed" / "candidate_events.jsonl")
    articles = _read_jsonl(CORPUS_DIR / "processed" / "processed_articles.jsonl")
    return {"events": events, "articles": articles}


def load_dictionary_matcher() -> Dict[str, Any]:
    """Compile entity dictionary index and boundary-safe regex matcher."""
    raw = _read_json(ENTITY_DICT_PATH) or []
    alias_map: Dict[str, int] = {}
    id_to_name: Dict[int, str] = {}
    id_to_type: Dict[int, str] = {}
    id_to_aliases: Dict[int, List[str]] = {}
    for idx, item in enumerate(raw, start=1):
        id_to_name[idx] = item["canonical_name"]
        id_to_type[idx] = item["entity_type"]
        id_to_aliases[idx] = list(item.get("aliases", [])) + [item["canonical_name"]]
        for al in id_to_aliases[idx]:
            alias_map[al.lower()] = idx
    matcher = compile_alias_matcher(alias_map) if alias_map else None
    return {
        "alias_map": alias_map,
        "id_to_name": id_to_name,
        "id_to_type": id_to_type,
        "id_to_aliases": id_to_aliases,
        "matcher": matcher,
        "total_entities": len(raw),
    }


def resolve_plot_path(plot_ref: str) -> Optional[Path]:
    """Resolve a saved visualization PNG inside research/results cleanly."""
    if not plot_ref:
        return None
    cand = Path(plot_ref)
    if not cand.is_absolute():
        cand_repo = REPO_ROOT / cand
        if cand_repo.exists():
            return cand_repo
        cand_res = RESULTS_DIR / cand.name
        if cand_res.exists():
            return cand_res
    elif cand.exists():
        return cand
    return None


def extract_case_study_event_intelligence(case_study: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract Section 1 Event Intelligence rows and metadata for a real case study."""
    articles = list(case_study.get("articles", []))
    dict_entities = set(case_study.get("dict_extracted_entities", []))
    oov_entities = set(case_study.get("oov_target_entities", []))
    comp_by_ent = case_study.get("comparison_by_entity", {})

    entity_nodes: List[Dict[str, Any]] = []
    all_entities = sorted(dict_entities | oov_entities | set(comp_by_ent.keys()))
    for idx, name in enumerate(all_entities, start=1):
        comp = comp_by_ent.get(name, {})
        entity_nodes.append(
            {
                "entity_id": idx,
                "canonical_name": name,
                "entity_type": "Dictionary Entity" if name in dict_entities else "OOV / Unseen in Dict",
                "in_dictionary": name in dict_entities,
                "consensus_label": comp.get("sacred_label", "neutral"),
                "num_sources": comp.get("collapsed_outlet_count", comp.get("raw_article_count", 0)),
            }
        )

    article_rows: List[Dict[str, Any]] = []
    evidence_rows: List[Dict[str, Any]] = []
    for art in articles:
        impacts = art.get("impacts", {})
        article_rows.append(
            {
                "Short ID": art.get("short_id", ""),
                "Outlet": art.get("outlet", "unknown"),
                "Published At": str(art.get("published_at", ""))[:19],
                "Language": art.get("language_bucket", "unknown"),
                "Extracted / Targeted Entities": ", ".join(sorted(impacts.keys())) or "None",
                "URL": art.get("url", ""),
                "Cleaned Text": art.get("cleaned_text", ""),
            }
        )
        for ent_name, imp in impacts.items():
            evidence_rows.append(
                {
                    "Short ID": art.get("short_id", ""),
                    "Outlet": art.get("outlet", "unknown"),
                    "Published At": str(art.get("published_at", ""))[:19],
                    "Entity": ent_name,
                    "Reported Impact": str(imp.get("reported_label", "neutral")).upper(),
                    "Reported Conf": round(float(imp.get("reported_confidence", 0.0)), 3),
                    "Lexicon Baseline Pred": str(imp.get("lexicon_pred_label", "n/a")).upper(),
                    "Evidence Sentence": imp.get("evidence_sentence", ""),
                }
            )

    timestamps = [str(a.get("published_at", ""))[:19] for a in articles if a.get("published_at")]
    return {
        "provenance": "REAL-WORLD EMPIRICAL CASE STUDY (Collected Hindi & Code-Mixed News + Annotated Reported Framing)",
        "event_id": case_study.get("event_id", ""),
        "title": case_study.get("title", ""),
        "domain": case_study.get("domain", ""),
        "num_articles": int(case_study.get("num_articles", len(articles))),
        "outlets": list(case_study.get("participating_outlets", [])),
        "earliest_timestamp": min(timestamps) if timestamps else "N/A",
        "latest_timestamp": max(timestamps) if timestamps else "N/A",
        "lexicon_agreement": case_study.get("lexicon_vs_annotated_agreement"),
        "missing_sources": list(case_study.get("missing_sources", [])),
        "collection_limitations": case_study.get("collection_limitations", ""),
        "entity_nodes": entity_nodes,
        "article_rows": article_rows,
        "evidence_rows": evidence_rows,
    }


def extract_corpus_event_intelligence(
    candidate_event: Mapping[str, Any],
    all_articles: Sequence[Mapping[str, Any]],
    dict_tools: Mapping[str, Any],
) -> Dict[str, Any]:
    """Inspect any candidate event from the full real corpus using live dict NER & evidence extraction."""
    eid = int(candidate_event["candidate_event_id"])
    ev_articles = [a for a in all_articles if a.get("candidate_event_id") == eid]
    ev_articles.sort(key=lambda x: str(x.get("published_at") or ""))

    alias_map = dict_tools.get("alias_map", {})
    id_to_name = dict_tools.get("id_to_name", {})
    id_to_type = dict_tools.get("id_to_type", {})
    id_to_aliases = dict_tools.get("id_to_aliases", {})
    matcher = dict_tools.get("matcher")

    entity_outlets: Dict[int, set] = {}
    article_rows: List[Dict[str, Any]] = []
    evidence_rows: List[Dict[str, Any]] = []

    for art in ev_articles:
        text = art.get("cleaned_text") or art.get("title") or ""
        matched_ids = sorted(extract_dict_entities_from_text(text, alias_map, compiled_matcher=matcher))
        ent_names = [id_to_name[i] for i in matched_ids if i in id_to_name]
        article_rows.append(
            {
                "Record ID": str(art.get("record_id", ""))[:12],
                "Outlet": art.get("outlet", "unknown"),
                "Connector": art.get("source_connector", "unknown"),
                "Published At": str(art.get("published_at", ""))[:19],
                "Language": art.get("language_bucket", "unknown"),
                "Syndication Cluster": art.get("syndication_cluster_id", "-"),
                "Cluster Size": int(art.get("syndication_cluster_size", 1)),
                "Matched Dictionary Entities": ", ".join(ent_names) or "None (dict-only)",
                "URL": art.get("url", ""),
                "Cleaned Text": text,
            }
        )
        for i in matched_ids:
            entity_outlets.setdefault(i, set()).add(art.get("outlet", "unknown"))
            ctx = extract_entity_context(text, id_to_aliases.get(i, [id_to_name[i]]), mode="window")
            evidence_rows.append(
                {
                    "Record ID": str(art.get("record_id", ""))[:12],
                    "Outlet": art.get("outlet", "unknown"),
                    "Entity": id_to_name[i],
                    "Direct Mention?": "YES" if ctx.has_direct_mention else "NO",
                    "Evidence Sentence": ctx.evidence_sentence,
                    "Window Context": ctx.context_text[:260],
                }
            )

    entity_nodes = [
        {
            "entity_id": i,
            "canonical_name": id_to_name[i],
            "entity_type": id_to_type.get(i, "Entity"),
            "in_dictionary": True,
            "consensus_label": "neutral",
            "num_sources": len(outs),
        }
        for i, outs in sorted(entity_outlets.items(), key=lambda kv: id_to_name[kv[0]])
    ]

    return {
        "provenance": "REAL-WORLD COLLECTED CORPUS (Live Dictionary NER + Sentence Window Localization; Raw Unannotated Observations)",
        "event_id": f"corpus_event_{eid}",
        "title": candidate_event.get("representative_text", "")[:140],
        "domain": f"{candidate_event.get('article_count', len(ev_articles))} articles | {candidate_event.get('unique_outlets', 0)} outlets | {candidate_event.get('independent_syndication_clusters', 0)} indep. syndication clusters",
        "num_articles": int(candidate_event.get("article_count", len(ev_articles))),
        "outlets": list(candidate_event.get("outlets", [])),
        "earliest_timestamp": str(candidate_event.get("earliest_published_at") or "N/A")[:19],
        "latest_timestamp": str(candidate_event.get("latest_published_at") or "N/A")[:19],
        "entity_nodes": entity_nodes,
        "article_rows": article_rows,
        "evidence_rows": evidence_rows,
    }


def build_narrative_consensus_summary(case_study: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute label distributions, outlet reporting breakdown, consensus scores, entropy & outliers."""
    comp_by_ent = case_study.get("comparison_by_entity", {})
    articles = list(case_study.get("articles", []))

    reported_counts: Counter = Counter()
    sacred_counts: Counter = Counter()
    unweighted_counts: Counter = Counter()

    entity_comparison_rows: List[Dict[str, Any]] = []
    for ent_name, comp in comp_by_ent.items():
        sc_lbl = str(comp.get("sacred_label", "neutral")).lower()
        uw_lbl = str(comp.get("unweighted_label", "neutral")).lower()
        sacred_counts[sc_lbl] += 1
        unweighted_counts[uw_lbl] += 1
        entity_comparison_rows.append(
            {
                "Entity": ent_name,
                "Raw Articles": int(comp.get("raw_article_count", 0)),
                "Collapsed Outlets": int(comp.get("collapsed_outlet_count", 0)),
                "Sacred Consensus": sc_lbl.upper(),
                "Sacred Score": round(float(comp.get("sacred_score", 0.0)), 4),
                "Sacred Disagreement Entropy": round(float(comp.get("sacred_disagreement", 0.0)), 4),
                "Unweighted Consensus": uw_lbl.upper(),
                "Unweighted Score": round(float(comp.get("unweighted_score", 0.0)), 4),
                "Unweighted Disagreement": round(float(comp.get("unweighted_disagreement", 0.0)), 4),
                "Divergence Note": "Labels Differ" if sc_lbl != uw_lbl else "Aligned",
            }
        )

    outlet_dist_raw = case_study.get("outlet_impact_distribution", {})
    outlet_rows: List[Dict[str, Any]] = []
    for outlet, counts in sorted(outlet_dist_raw.items()):
        p = int(counts.get("positive", 0))
        n = int(counts.get("negative", 0))
        neu = int(counts.get("neutral", 0))
        mix = int(counts.get("mixed", 0))
        outlet_rows.append(
            {
                "Outlet": outlet,
                "Positive": p,
                "Negative": n,
                "Neutral": neu,
                "Mixed": mix,
                "Total Claims": p + n + neu + mix,
            }
        )

    # Compute claim-level deviations against entity Sacred Score and merge minority evidence
    outlier_branch_rows: List[Dict[str, Any]] = []
    for art in articles:
        outlet = art.get("outlet", "unknown")
        sid = art.get("short_id", "")
        for ent_name, imp in art.get("impacts", {}).items():
            lbl = str(imp.get("reported_label", "neutral")).lower()
            conf = float(imp.get("reported_confidence", 0.0))
            reported_counts[lbl] += 1
            comp = comp_by_ent.get(ent_name, {})
            sc_score = float(comp.get("sacred_score", 0.0))
            n_outlets = int(comp.get("collapsed_outlet_count", 1))
            s_val = signed_impact(lbl, conf)
            dev = compute_branch_deviation(s_val, sc_score)
            flagged = is_outlier_branch(dev, n_outlets, threshold=BRANCH_DEVIATION_THRESHOLD)
            outlier_branch_rows.append(
                {
                    "Entity": ent_name,
                    "Outlet": outlet,
                    "Short ID": sid,
                    "Reported Impact": lbl.upper(),
                    "Confidence": round(conf, 3),
                    "Signed Impact": round(s_val, 3),
                    "Entity Sacred Score": round(sc_score, 3),
                    "Branch Deviation": round(dev, 3),
                    "Outlier Branch?": "YES" if flagged else "NO",
                    "Evidence Sentence": imp.get("evidence_sentence", ""),
                }
            )

    distribution_long: List[Dict[str, Any]] = []
    for lbl in IMPACT_LABELS:
        distribution_long.append({"Distribution": "Outlet Article Claims", "Label": lbl, "Count": int(reported_counts.get(lbl, 0))})
        distribution_long.append({"Distribution": "Sacred Consensus (Entities)", "Label": lbl, "Count": int(sacred_counts.get(lbl, 0))})
        distribution_long.append({"Distribution": "Unweighted Baseline (Entities)", "Label": lbl, "Count": int(unweighted_counts.get(lbl, 0))})

    return {
        "entity_comparison_rows": entity_comparison_rows,
        "distribution_long": distribution_long,
        "outlet_rows": outlet_rows,
        "outlier_branch_rows": outlier_branch_rows,
        "minority_evidence": list(case_study.get("minority_and_contradictory_evidence", [])),
    }


def build_temporal_analysis_rows(
    case_study: Mapping[str, Any],
    global_trust_trajectory: Optional[Mapping[str, Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Prepare narrative evolution, trust evolution, criticality index, and Sacred vs Unweighted series."""
    timeline = sorted(case_study.get("timeline", []), key=lambda x: int(x.get("step", 0)))
    score_long: List[Dict[str, Any]] = []
    disagreement_long: List[Dict[str, Any]] = []
    sci_rows: List[Dict[str, Any]] = []

    for pt in timeline:
        step = int(pt.get("step", 0))
        ts = str(pt.get("timestamp", ""))[:19]
        outlet = pt.get("outlet", "")
        sc_lbl = str(pt.get("sacred_label", "")).upper()
        uw_lbl = str(pt.get("unweighted_label", "")).upper()

        score_long.append(
            {
                "Step": step,
                "Timestamp": ts,
                "Outlet": outlet,
                "Method": "Sacred Consensus",
                "Signed Score": float(pt.get("sacred_score", 0.0)),
                "Label": sc_lbl,
            }
        )
        score_long.append(
            {
                "Step": step,
                "Timestamp": ts,
                "Outlet": outlet,
                "Method": "Unweighted Aggregation",
                "Signed Score": float(pt.get("unweighted_score", 0.0)),
                "Label": uw_lbl,
            }
        )
        disagreement_long.append(
            {
                "Step": step,
                "Timestamp": ts,
                "Outlet": outlet,
                "Method": "Sacred Consensus",
                "Disagreement Entropy": float(pt.get("sacred_disagreement", 0.0)),
            }
        )
        disagreement_long.append(
            {
                "Step": step,
                "Timestamp": ts,
                "Outlet": outlet,
                "Method": "Unweighted Aggregation",
                "Disagreement Entropy": float(pt.get("unweighted_disagreement", 0.0)),
            }
        )
        sci_rows.append(
            {
                "Step": step,
                "Timestamp": ts,
                "Outlet": outlet,
                "Short ID": pt.get("short_id", ""),
                "Sacred Label": sc_lbl,
                "Sacred Score": round(float(pt.get("sacred_score", 0.0)), 4),
                "Unweighted Label": uw_lbl,
                "Unweighted Score": round(float(pt.get("unweighted_score", 0.0)), 4),
                "SCI Score": round(float(pt.get("sci_score", 0.0)), 4),
                "SCI Status": str(pt.get("sci_status", "STABLE")).upper(),
            }
        )

    pre_trust = case_study.get("pre_event_trust", {})
    post_trust = case_study.get("post_event_trust", {})
    outlet_trust_rows: List[Dict[str, Any]] = []
    for outlet in sorted(set(pre_trust.keys()) | set(post_trust.keys())):
        pre_v = float(pre_trust.get(outlet, 0.5))
        p_info = post_trust.get(outlet, {})
        post_v = float(p_info.get("trust_score", pre_v)) if isinstance(p_info, dict) else float(p_info)
        outlet_trust_rows.append(
            {
                "Outlet": outlet,
                "Pre-Event Trust": round(pre_v, 4),
                "Post-Event Trust": round(post_v, 4),
                "Trust Delta": round(float(p_info.get("delta", post_v - pre_v)) if isinstance(p_info, dict) else (post_v - pre_v), 4),
                "Status": str(p_info.get("status", "watchlist")).upper() if isinstance(p_info, dict) else "WATCHLIST",
                "Claims": int(p_info.get("claims", 0)) if isinstance(p_info, dict) else 0,
                "Drifts Flagged": int(p_info.get("drifts", 0)) if isinstance(p_info, dict) else 0,
            }
        )

    global_trust_long: List[Dict[str, Any]] = []
    if global_trust_trajectory:
        for outlet, seq in sorted(global_trust_trajectory.items()):
            for idx, val in enumerate(seq):
                global_trust_long.append(
                    {
                        "Checkpoint": idx,
                        "Phase": "Init" if idx == 0 else f"After Event {idx}",
                        "Outlet": outlet,
                        "Trust Score": float(val),
                    }
                )

    return {
        "final_sci": case_study.get("final_sci", {"score": 0.0, "status": "STABLE"}),
        "score_long": score_long,
        "disagreement_long": disagreement_long,
        "sci_rows": sci_rows,
        "outlet_trust_rows": outlet_trust_rows,
        "global_trust_long": global_trust_long,
    }


def build_real_consensus_benchmark_rows(artifacts: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Build combined Sacred Consensus vs baselines table on the 24 real+curated events."""
    cb = artifacts.get("consensus_benchmark") or {}
    sv = artifacts.get("statistical_validation") or {}
    raw_res = cb.get("real_curated_results", {})
    stat_map = sv.get("consensus_real_24_events", {}).get("sc_v1_vs_baselines", {})

    rows: List[Dict[str, Any]] = []
    for method, metrics in raw_res.items():
        st = stat_map.get(method, {})
        mc = st.get("mcnemar", {})
        hc = st.get("holm_correction", {})
        pb = st.get("paired_bootstrap", {})
        ci = pb.get("delta_ci_95")
        rows.append(
            {
                "Method": method,
                "Accuracy": metrics.get("accuracy"),
                "Macro-F1": metrics.get("macro_f1"),
                "Cohen Kappa": metrics.get("cohen_kappa"),
                "Signed MAE": metrics.get("signed_mae"),
                "ECE": metrics.get("ece"),
                "Brier Score": metrics.get("brier_score"),
                "Exact McNemar p (vs SC-v1)": mc.get("exact_p_value"),
                "Cohen g": mc.get("cohen_g"),
                "95% Event Boot Δ CI (SC-v1 - Method)": str(ci) if ci is not None else "Reference",
                "Holm Adj p": hc.get("holm_adjusted_p"),
                "Sig (alpha=0.05)?": "YES" if hc.get("significant_0_05") else ("Reference" if method.startswith("sacred_") else "no"),
            }
        )
    return rows


def build_multiseed_regime_rows(artifacts: Mapping[str, Any], regime: str) -> List[Dict[str, Any]]:
    """Build 10-seed statistical comparison table for a synthetic stress regime."""
    sv = artifacts.get("statistical_validation") or {}
    reg_stat = sv.get("consensus_10seed_regimes", {}).get(regime)
    if reg_stat:
        sc_name = reg_stat.get("evaluated_sc_variant", "sacred_consensus_v1")
        rows: List[Dict[str, Any]] = []
        first = True
        for baseline, comp in reg_stat.get("comparisons", {}).items():
            ac = comp.get("accuracy", {})
            f1 = comp.get("macro_f1", {})
            hc = comp.get("holm_accuracy", {})
            if first:
                rows.append(
                    {
                        "Method": f"{sc_name} (Evaluated)",
                        "Acc Mean±Std": f"{ac.get('a_mean', 0):.3f}±{ac.get('a_std', 0):.3f}",
                        "Macro-F1 Mean±Std": f"{f1.get('a_mean', 0):.3f}±{f1.get('a_std', 0):.3f}",
                        "Paired Δ Acc (SC - Base)": "Reference",
                        "95% Boot CI": "Reference",
                        "Cohen d": "Reference",
                        "Wilcoxon p": "Reference",
                        "Holm Adj p": "Reference",
                        "Sig?": "Reference",
                    }
                )
                first = False
            rows.append(
                {
                    "Method": baseline,
                    "Acc Mean±Std": f"{ac.get('b_mean', 0):.3f}±{ac.get('b_std', 0):.3f}",
                    "Macro-F1 Mean±Std": f"{f1.get('b_mean', 0):.3f}±{f1.get('b_std', 0):.3f}",
                    "Paired Δ Acc (SC - Base)": f"{ac.get('paired_delta_mean', 0):+.3f}",
                    "95% Boot CI": str(ac.get("bootstrap_ci_95")),
                    "Cohen d": f"{ac['cohen_d']:+.2f}" if ac.get("cohen_d") is not None else "const Δ",
                    "Wilcoxon p": f"{ac.get('wilcoxon_p', 1.0):.4f}",
                    "Holm Adj p": f"{hc.get('holm_adjusted_p', 1.0):.4f}",
                    "Sig?": "YES" if hc.get("significant_0_05") else "no",
                }
            )
        return rows

    # Fallback for regimes evaluated in the 5-seed consensus benchmark (e.g. sudden_corruption_recovery)
    cb = artifacts.get("consensus_benchmark") or {}
    reg_cb = cb.get("regime_results", {}).get(regime, {})
    return [
        {
            "Method": m,
            "Acc Mean±Std": f"{d.get('accuracy_mean', 0):.3f}±{d.get('accuracy_std', 0):.3f}",
            "Macro-F1 Mean±Std": f"{d.get('macro_f1_mean', 0):.3f}",
            "Paired Δ Acc (SC - Base)": "5-seed suite",
            "95% Boot CI": "See 5-seed summary",
            "Cohen d": "-",
            "Wilcoxon p": "-",
            "Holm Adj p": "-",
            "Sig?": "n/a",
        }
        for m, d in reg_cb.items()
    ]


def build_ablation_comparison_rows(artifacts: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Combine held-out 3-seed ablations and 10-seed statistical significance audit."""
    abl = artifacts.get("ablation_sensitivity") or {}
    sv = artifacts.get("statistical_validation") or {}
    held = abl.get("ablation_results_heldout_test", {})
    stat_abls = sv.get("component_ablations_10seeds", {}).get("ablations_vs_complete", {})

    rows: List[Dict[str, Any]] = []
    for variant, metrics in held.items():
        st = stat_abls.get(variant, {})
        ac = st.get("accuracy_complete_minus_ablated", {})
        hc = st.get("holm_accuracy", {})
        ci = ac.get("bootstrap_ci_95")
        d_val = ac.get("cohen_d")
        rows.append(
            {
                "Variant": variant,
                "3-Seed Test Acc Mean±Std": f"{metrics.get('accuracy_mean', 0):.3f}±{metrics.get('accuracy_std', 0):.3f}",
                "3-Seed Macro-F1": round(float(metrics.get("macro_f1_mean", 0.0)), 4),
                "Dup-Phase Acc": metrics.get("dup_phase_acc_mean"),
                "Post-Recovery Acc": metrics.get("post_recovery_acc_mean"),
                "10-Seed ΔAcc (Complete - Ablated)": f"{ac['paired_delta_mean']:+.3f}" if "paired_delta_mean" in ac else "Reference",
                "10-Seed 95% Boot CI": str(ci) if ci is not None else "Reference",
                "Cohen d": f"{d_val:+.2f}" if isinstance(d_val, (int, float)) else ("const Δ (σ≈0)" if st else "Reference"),
                "Holm Adj p": f"{hc['holm_adjusted_p']:.4f}" if "holm_adjusted_p" in hc else "Reference",
                "Sig?": "YES" if hc.get("significant_0_05") else ("Reference" if variant == "complete" else "no"),
            }
        )
    return rows
