"""Reproducible benchmark for Hindi news entity extraction and resolution.

Compares:
1. ai4bharat/IndicNER (live when transformers + weights available; hybrid + standalone)
2. mirfan899/hindi-roberta-ner (live when transformers + weights available; hybrid + standalone)
3. Dictionary-based extraction (entities.extract guarded matcher + unguarded ablation)
4. Hybrid NER + dictionary matching (canonical linking + unmatched OOV retention)
5. Deterministic span-resolution diagnostic (entities.extract.resolve_entity on gold PER/ORG/LOC spans)

Usage:
    python -m research.experiments.benchmark_entities
    python -m research.experiments.benchmark_entities --with-live-ner
"""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from entities.extract import (
    DICT_FILE,
    compile_alias_matcher,
    extract_dict_entities_from_text,
    resolve_entity,
)
from reproducibility import set_global_seed

DEFAULT_CONFIG_PATH = os.path.join("research", "configs", "entity_benchmark_config.json")
RESULTS_DIR = Path("research") / "results"
ENTITY_TYPES = ("PER", "ORG", "LOC", "DOMAIN")

# Canonical entity_dict.json entity_type -> standardized 4-class evaluation taxonomy
DICT_TYPE_TO_NORM: Dict[str, str] = {
    "Country": "LOC",
    "State": "LOC",
    "City": "LOC",
    "Region": "LOC",
    "Political Party": "ORG",
    "Political Alliance": "ORG",
    "Institution": "ORG",
    "Government": "ORG",
    "Judiciary": "ORG",
    "Enforcement Agency": "ORG",
    "Armed Forces": "ORG",
    "Science Agency": "ORG",
    "Regulator": "ORG",
    "Exchange": "ORG",
    "Bank": "ORG",
    "NBFC": "ORG",
    "Insurer": "ORG",
    "Fintech": "ORG",
    "Company": "ORG",
    "Organization": "ORG",
    "Index": "DOMAIN",
    "Currency": "DOMAIN",
    "Financial Instrument": "DOMAIN",
    "Financial Market": "DOMAIN",
    "Commodity": "DOMAIN",
    "Sector": "DOMAIN",
    "Macro Indicator": "DOMAIN",
    "Social Group": "DOMAIN",
}

NER_TAG_TO_NORM: Dict[str, str] = {
    "PER": "PER",
    "PERSON": "PER",
    "B-PER": "PER",
    "I-PER": "PER",
    "ORG": "ORG",
    "ORGANIZATION": "ORG",
    "B-ORG": "ORG",
    "I-ORG": "ORG",
    "LOC": "LOC",
    "LOCATION": "LOC",
    "GPE": "LOC",
    "B-LOC": "LOC",
    "I-LOC": "LOC",
    "MISC": "DOMAIN",
    "DOMAIN": "DOMAIN",
}


def load_dictionary_index(
    dict_path: str = DICT_FILE,
) -> Tuple[Dict[str, int], Dict[int, str], Dict[int, str]]:
    """Load alias->id, id->canonical_name, and id->normalized_type without DB side effects."""
    with open(dict_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    alias_to_id: Dict[str, int] = {}
    id_to_name: Dict[int, str] = {}
    id_to_norm_type: Dict[int, str] = {}
    for eid, item in enumerate(data, start=1):
        cname = item["canonical_name"]
        norm_type = DICT_TYPE_TO_NORM.get(item["entity_type"], "ORG")
        id_to_name[eid] = cname
        id_to_norm_type[eid] = norm_type
        for al in item["aliases"]:
            key = al.strip().lower()
            if key and key not in alias_to_id:
                alias_to_id[key] = eid
    return alias_to_id, id_to_name, id_to_norm_type


def normalize_surface(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\u0900-\u097F]+", " ", (s or "").lower())).strip()


def _unguarded_dict_extract(text: str, matcher, alias_map: Mapping[str, int]) -> Set[int]:
    """Baseline regex dictionary matching WITHOUT CASE_SENSITIVE_ACRONYMS or AMBIGUOUS_CONTEXT_CUES."""
    if not text or matcher is None:
        return set()
    matched: Set[int] = set()
    for m in matcher.finditer(text):
        key = m.group(1).strip().lower()
        eid = alias_map.get(key)
        if eid is not None:
            matched.add(eid)
    return matched


def predict_for_document(
    text: str,
    mode: str,
    alias_map: Dict[str, int],
    id_to_name: Dict[int, str],
    id_to_norm_type: Dict[int, str],
    matcher: Any,
    ner_spans: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Run an extraction/resolution mode on one document and return structured entity predictions.

    Returns unique document-level predicted entities with keys:
      key (normalized canonical or OOV surface), canonical_name (or None if OOV),
      entity_type (PER|ORG|LOC|DOMAIN), in_dict (bool), raw_surfaces (list).
    """
    preds_by_key: Dict[str, Dict[str, Any]] = {}

    if mode == "dict_unguarded":
        for eid in sorted(_unguarded_dict_extract(text, matcher, alias_map)):
            cname = id_to_name[eid]
            preds_by_key[f"dict::{cname}"] = {
                "key": f"dict::{cname}",
                "canonical_name": cname,
                "entity_type": id_to_norm_type[eid],
                "in_dict": True,
                "surfaces": [cname],
            }
        return list(preds_by_key.values())

    if mode in ("dict_only", "hybrid"):
        for eid in sorted(extract_dict_entities_from_text(text, alias_map, compiled_matcher=matcher)):
            cname = id_to_name[eid]
            preds_by_key[f"dict::{cname}"] = {
                "key": f"dict::{cname}",
                "canonical_name": cname,
                "entity_type": id_to_norm_type[eid],
                "in_dict": True,
                "surfaces": [cname],
            }

    if mode in ("ner_only", "hybrid") and ner_spans is not None:
        for sp in ner_spans:
            word = (sp.get("word") or sp.get("surface") or "").strip().lstrip("#").strip()
            if not word or len(word) < 2:
                continue
            raw_tag = (sp.get("entity_group") or sp.get("entity") or sp.get("entity_type") or "ORG").upper()
            norm_type = NER_TAG_TO_NORM.get(raw_tag, "ORG")
            eid = resolve_entity(
                word,
                alias_map,
                compiled_matcher=matcher,
                entity_group=norm_type,
                context_text=text,
            )
            if eid is not None:
                cname = id_to_name[eid]
                k = f"dict::{cname}"
                if k not in preds_by_key:
                    preds_by_key[k] = {
                        "key": k,
                        "canonical_name": cname,
                        "entity_type": id_to_norm_type[eid],
                        "in_dict": True,
                        "surfaces": [word],
                    }
                else:
                    preds_by_key[k]["surfaces"].append(word)
            else:
                norm_surf = normalize_surface(word)
                if not norm_surf:
                    continue
                k = f"oov::{norm_surf}"
                if k not in preds_by_key:
                    preds_by_key[k] = {
                        "key": k,
                        "canonical_name": None,
                        "entity_type": norm_type,
                        "in_dict": False,
                        "surfaces": [word],
                    }
                else:
                    preds_by_key[k]["surfaces"].append(word)

    return list(preds_by_key.values())


def _prf1(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _match_gold_to_pred(
    gold_items: Sequence[Dict[str, Any]],
    pred_items: Sequence[Dict[str, Any]],
) -> Tuple[Set[int], Set[int], List[Tuple[int, int]]]:
    """Match unique document-level gold entities to predicted entities.

    Matching rules:
    - Exact canonical_name match for dictionary-resolved items.
    - Exact normalized surface match OR normalized canonical/surface overlap for OOV mentions.
      Co-referring OOV surface predictions matching an already-matched gold OOV entity
      (e.g., both 'Starlink' and 'स्टारलिंक' resolving to OOV 'Starlink') are treated as
      already-linked mentions rather than spurious false positives.
    """
    matched_g: Set[int] = set()
    matched_p: Set[int] = set()
    pairs: List[Tuple[int, int]] = []

    for gi, g in enumerate(gold_items):
        g_can = g["canonical_name"]
        g_surfs = {normalize_surface(s) for s in g["surfaces"]} | {normalize_surface(g_can)}
        for pi, p in enumerate(pred_items):
            if p["in_dict"] and g["in_dict"] and p["canonical_name"] == g_can:
                matched_g.add(gi)
                matched_p.add(pi)
                pairs.append((gi, pi))
            elif not p["in_dict"] and not g["in_dict"]:
                p_surfs = {normalize_surface(s) for s in p["surfaces"]}
                if g_surfs & p_surfs:
                    matched_g.add(gi)
                    matched_p.add(pi)
                    pairs.append((gi, pi))

    return matched_g, matched_p, pairs


def evaluate_predictions(
    records: Sequence[Dict[str, Any]],
    preds_per_doc: Sequence[Sequence[Dict[str, Any]]],
    slices: Sequence[str],
) -> Dict[str, Any]:
    """Compute micro/macro P/R/F1, per-type F1, resolution accuracy, OOV coverage, slice recall, and error taxonomy."""
    total_tp = total_fp = total_fn = 0
    type_counts: Dict[str, List[int]] = {t: [0, 0, 0] for t in ENTITY_TYPES}

    in_dict_gold_total = 0
    in_dict_correct_resolved = 0
    wrong_canonical_errors = 0

    oov_gold_total = 0
    oov_gold_hit = 0

    slice_stats: Dict[str, List[int]] = {s: [0, 0] for s in slices}  # [hit, total]
    error_counts: Counter = Counter()
    error_examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec, pred_items in zip(records, preds_per_doc):
        # Deduplicate gold entities at document level by (canonical_name, entity_type)
        gold_map: Dict[str, Dict[str, Any]] = {}
        for m in rec["gold_mentions"]:
            cname = m["canonical_name"]
            if cname not in gold_map:
                gold_map[cname] = {
                    "canonical_name": cname,
                    "entity_type": m["entity_type"],
                    "in_dict": bool(m["in_dict"]),
                    "surfaces": [m["surface"]],
                    "slices": set(m.get("slices", [])),
                }
            else:
                gold_map[cname]["surfaces"].append(m["surface"])
                gold_map[cname]["slices"].update(m.get("slices", []))
        gold_items = list(gold_map.values())

        matched_g, matched_p, _ = _match_gold_to_pred(gold_items, pred_items)

        total_tp += len(matched_g)
        total_fp += len(pred_items) - len(matched_p)
        total_fn += len(gold_items) - len(matched_g)

        for gi, g in enumerate(gold_items):
            et = g["entity_type"]
            if gi in matched_g:
                type_counts[et][0] += 1
            else:
                type_counts[et][2] += 1

            if g["in_dict"]:
                in_dict_gold_total += 1
                if gi in matched_g:
                    in_dict_correct_resolved += 1
            else:
                oov_gold_total += 1
                if gi in matched_g:
                    oov_gold_hit += 1

            for sl in g["slices"]:
                if sl in slice_stats:
                    slice_stats[sl][1] += 1
                    if gi in matched_g:
                        slice_stats[sl][0] += 1

            if "code_mixed" in rec.get("doc_slices", []) and "code_mixed" not in g["slices"]:
                slice_stats["code_mixed"][1] += 1
                if gi in matched_g:
                    slice_stats["code_mixed"][0] += 1

            if gi not in matched_g:
                if not g["in_dict"]:
                    err_cat = "fn_oov_unseen"
                elif g["slices"] & {"hindi_transliteration", "canonical_mismatch_hazard"}:
                    err_cat = "fn_surface_variation_or_translit"
                else:
                    err_cat = "fn_other_missed"
                error_counts[err_cat] += 1
                if len(error_examples[err_cat]) < 5:
                    error_examples[err_cat].append(
                        {"short_id": rec["short_id"], "gold": g["canonical_name"], "surfaces": g["surfaces"]}
                    )

        gold_surface_text_norm = {normalize_surface(s) for g in gold_items for s in g["surfaces"]}
        text_lower = rec["cleaned_text"].lower()
        for pi, p in enumerate(pred_items):
            if pi not in matched_p:
                type_counts[p["entity_type"]][1] += 1
                p_name = p["canonical_name"] or p["surfaces"][0]
                is_canonical_mismatch = any(
                    (g["in_dict"] is False and any(normalize_surface(s) in normalize_surface(gs) or normalize_surface(gs) in normalize_surface(s) for gs in g["surfaces"] for s in p["surfaces"]))
                    or (p["in_dict"] and any(w in text_lower for w in ("एनसीपी", "ncp", "टाटा संस", "रिलायंस कंज्यूमर")))
                    for g in gold_items
                )
                if is_canonical_mismatch:
                    wrong_canonical_errors += 1
                    err_cat = "fp_canonical_mismatch"
                elif "ambiguous_alias" in rec.get("doc_slices", []) and p_name in {
                    "Gold", "Aam Aadmi Party", "Power Sector", "Samajwadi Party", "IT Sector", "Enforcement Directorate", "Uttar Pradesh"
                }:
                    err_cat = "fp_ambiguous_word_trap"
                else:
                    err_cat = "fp_spurious_other"
                error_counts[err_cat] += 1
                if len(error_examples[err_cat]) < 5:
                    error_examples[err_cat].append(
                        {"short_id": rec["short_id"], "predicted": p_name, "type": p["entity_type"]}
                    )

    micro = _prf1(total_tp, total_fp, total_fn)
    per_type: Dict[str, Dict[str, Any]] = {}
    for t in ENTITY_TYPES:
        per_type[t] = _prf1(*type_counts[t])
    macro_f1 = round(sum(per_type[t]["f1"] for t in ENTITY_TYPES) / len(ENTITY_TYPES), 4)

    res_acc = round(in_dict_correct_resolved / in_dict_gold_total, 4) if in_dict_gold_total else 0.0
    oov_cov = round(oov_gold_hit / oov_gold_total, 4) if oov_gold_total else 0.0

    slice_recall = {
        sl: {
            "hits": hit,
            "total": tot,
            "recall": round(hit / tot, 4) if tot > 0 else 0.0,
        }
        for sl, (hit, tot) in slice_stats.items()
    }

    return {
        "micro": micro,
        "macro_f1": macro_f1,
        "per_type": per_type,
        "entity_resolution_accuracy": res_acc,
        "in_dict_hits": in_dict_correct_resolved,
        "in_dict_total": in_dict_gold_total,
        "wrong_canonical_errors": wrong_canonical_errors,
        "oov_coverage": oov_cov,
        "oov_hits": oov_gold_hit,
        "oov_total": oov_gold_total,
        "slice_recall": slice_recall,
        "error_categories": dict(error_counts),
        "error_examples": dict(error_examples),
    }


def _load_hf_ner_pipeline(model_name: str, aggregation_strategy: str = "simple") -> Any:
    from transformers import pipeline

    return pipeline("ner", model=model_name, aggregation_strategy=aggregation_strategy, device=-1)


def generate_entity_plots(
    results: Mapping[str, Dict[str, Any]],
    out_dir: Path = RESULTS_DIR,
) -> List[str]:
    """Generate comparative metrics, per-entity-type F1, and difficulty-slice recall charts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    systems = list(results.keys())
    if not systems:
        return saved

    # 1. Precision, Recall, Macro-F1, Resolution Accuracy, OOV Coverage comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(systems))
    w = 0.16
    bars = [
        ("Micro Precision", [results[s]["micro"]["precision"] for s in systems]),
        ("Micro Recall", [results[s]["micro"]["recall"] for s in systems]),
        ("Macro-F1 (Types)", [results[s]["macro_f1"] for s in systems]),
        ("Resolution Acc", [results[s]["entity_resolution_accuracy"] for s in systems]),
        ("OOV Coverage", [results[s]["oov_coverage"] for s in systems]),
    ]
    for i, (label, vals) in enumerate(bars):
        ax.bar(x + (i - 2) * w, vals, w, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Entity Extraction & Resolution Comparison")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p1 = out_dir / "entity_metrics_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Per-entity-type F1 comparison
    fig, ax = plt.subplots(figsize=(9, 4.5))
    tx = np.arange(len(ENTITY_TYPES))
    bw = 0.8 / max(1, len(systems))
    for si, sys_name in enumerate(systems):
        vals = [results[sys_name]["per_type"][t]["f1"] for t in ENTITY_TYPES]
        ax.bar(tx + (si - (len(systems) - 1) / 2) * bw, vals, bw, label=sys_name)
    ax.set_xticks(tx)
    ax.set_xticklabels(ENTITY_TYPES)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Entity-Type F1 Breakdown (PER / ORG / LOC / DOMAIN)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p2 = out_dir / "entity_per_type_f1.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Hard-case slice recall comparison
    slice_names = list(next(iter(results.values()))["slice_recall"].keys())
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sx = np.arange(len(slice_names))
    for si, sys_name in enumerate(systems):
        vals = [results[sys_name]["slice_recall"][sl]["recall"] for sl in slice_names]
        ax.bar(sx + (si - (len(systems) - 1) / 2) * bw, vals, bw, label=sys_name)
    ax.set_xticks(sx)
    ax.set_xticklabels(slice_names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Recall")
    ax.set_title("Recall on Difficult Entity Slices")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p3 = out_dir / "entity_hard_slices_recall.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def run_benchmark(
    config_path: str = DEFAULT_CONFIG_PATH,
    with_live_ner: bool = False,
    generate_visuals: bool = True,
    ner_loader: Optional[Callable[[str, str], Any]] = None,
) -> Dict[str, Any]:
    """Run reproducible entity extraction & resolution benchmark."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    with open(cfg["gold_dataset_path"], "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    alias_map, id_to_name, id_to_norm_type = load_dictionary_index(cfg["entity_dict_path"])
    matcher = compile_alias_matcher(alias_map)
    slices = list(cfg["slices"])

    system_results: Dict[str, Dict[str, Any]] = {}
    skipped_models: Dict[str, str] = {}

    # 1. Unguarded dictionary baseline + guarded production dictionary extraction (always live)
    for dict_mode in ("dict_unguarded", "dict_only"):
        preds = [
            predict_for_document(r["cleaned_text"], dict_mode, alias_map, id_to_name, id_to_norm_type, matcher)
            for r in records
        ]
        system_results[dict_mode] = evaluate_predictions(records, preds, slices)

    # 2. Deterministic Resolution + Hybrid Pipeline Audit (feeds annotated PER/ORG/LOC spans into resolve_entity)
    span_diag_preds_ner_only = []
    span_diag_preds_hybrid = []
    for r in records:
        per_org_loc_spans = [
            {"word": m["surface"], "entity_group": m["entity_type"]}
            for m in r["gold_mentions"]
            if m["entity_type"] in ("PER", "ORG", "LOC")
        ]
        span_diag_preds_ner_only.append(
            predict_for_document(
                r["cleaned_text"], "ner_only", alias_map, id_to_name, id_to_norm_type, matcher, ner_spans=per_org_loc_spans
            )
        )
        span_diag_preds_hybrid.append(
            predict_for_document(
                r["cleaned_text"], "hybrid", alias_map, id_to_name, id_to_norm_type, matcher, ner_spans=per_org_loc_spans
            )
        )
    span_diagnostic = {
        "resolution_diag_per_org_loc_only": evaluate_predictions(records, span_diag_preds_ner_only, slices),
        "resolution_diag_hybrid": evaluate_predictions(records, span_diag_preds_hybrid, slices),
    }

    # 3. Live neural NER models (IndicNER + mirfan899/hindi-roberta-ner)
    loader = ner_loader or _load_hf_ner_pipeline
    if with_live_ner:
        for model_key, mcfg in cfg["models"].items():
            mname = mcfg["model_name"]
            agg = mcfg.get("aggregation_strategy", "simple")
            try:
                pipe = loader(mname, agg)
                raw_doc_spans = [pipe(r["cleaned_text"]) for r in records]
                p_ner = [
                    predict_for_document(
                        r["cleaned_text"], "ner_only", alias_map, id_to_name, id_to_norm_type, matcher, ner_spans=sp
                    )
                    for r, sp in zip(records, raw_doc_spans)
                ]
                p_hyb = [
                    predict_for_document(
                        r["cleaned_text"], "hybrid", alias_map, id_to_name, id_to_norm_type, matcher, ner_spans=sp
                    )
                    for r, sp in zip(records, raw_doc_spans)
                ]
                system_results[f"{model_key}_only"] = evaluate_predictions(records, p_ner, slices)
                system_results[f"hybrid_{model_key}"] = evaluate_predictions(records, p_hyb, slices)
            except Exception as exc:
                skipped_models[model_key] = f"{mname}: {exc}"
    else:
        for model_key, mcfg in cfg["models"].items():
            skipped_models[model_key] = f"{mcfg['model_name']}: skipped (--with-live-ner not set)"

    plot_sources = dict(system_results)
    plot_sources.update(span_diagnostic)
    plots: List[str] = generate_entity_plots(plot_sources) if generate_visuals else []

    return {
        "experiment_name": cfg["experiment_name"],
        "seed": seed,
        "dataset": {
            "num_articles": len(records),
            "num_gold_mentions": sum(len(r["gold_mentions"]) for r in records),
            "dictionary_entities": len(id_to_name),
        },
        "live_results": system_results,
        "resolution_layer_diagnostic": span_diagnostic,
        "skipped_models": skipped_models,
        "plots": plots,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    ds = report["dataset"]
    lines = [
        "# Hindi News Entity Extraction & Resolution Benchmark Report",
        "",
        f"- **Gold Dataset:** {ds['num_articles']} real Hindi/code-mixed articles ({ds['num_gold_mentions']} gold mentions), `entity_dict.json` size = {ds['dictionary_entities']} canonical entities",
        "",
        "## 1. Live System Comparison",
        "",
        "| System | Micro P | Micro R | Micro F1 | Macro-F1 (Types) | PER F1 | ORG F1 | LOC F1 | DOMAIN F1 | Resolution Acc | OOV Cov | Wrong Canon |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, v in report["live_results"].items():
        m = v["micro"]
        pt = v["per_type"]
        lines.append(
            f"| `{name}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {v['macro_f1']:.4f} | "
            f"{pt['PER']['f1']:.4f} | {pt['ORG']['f1']:.4f} | {pt['LOC']['f1']:.4f} | {pt['DOMAIN']['f1']:.4f} | "
            f"{v['entity_resolution_accuracy']:.4f} | {v['oov_coverage']:.4f} | {v['wrong_canonical_errors']} |"
        )

    lines.extend([
        "",
        "## 2. Deterministic Resolution & Hybrid Layer Diagnostic (Gold PER/ORG/LOC Spans — Not Live Model Weights)",
        "",
        "| Diagnostic Mode | Micro P | Micro R | Micro F1 | Macro-F1 (Types) | PER F1 | ORG F1 | LOC F1 | DOMAIN F1 | Resolution Acc | OOV Cov |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, v in report["resolution_layer_diagnostic"].items():
        m = v["micro"]
        pt = v["per_type"]
        lines.append(
            f"| `{name}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {v['macro_f1']:.4f} | "
            f"{pt['PER']['f1']:.4f} | {pt['ORG']['f1']:.4f} | {pt['LOC']['f1']:.4f} | {pt['DOMAIN']['f1']:.4f} | "
            f"{v['entity_resolution_accuracy']:.4f} | {v['oov_coverage']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Difficult Slice Recall Breakdown",
        "",
        "| System / Diagnostic | ambiguous_alias | short_entity | hindi_translit | code_mixed | oov_unseen | canon_mismatch |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    all_views = dict(report["live_results"])
    all_views.update(report["resolution_layer_diagnostic"])
    for name, v in all_views.items():
        sr = v["slice_recall"]
        lines.append(
            f"| `{name}` | {sr['ambiguous_alias']['recall']:.4f} | {sr['short_entity']['recall']:.4f} | "
            f"{sr['hindi_transliteration']['recall']:.4f} | {sr['code_mixed']['recall']:.4f} | "
            f"{sr['oov_unseen']['recall']:.4f} | {sr['canonical_mismatch_hazard']['recall']:.4f} |"
        )

    lines.extend(["", "## 4. Error Categories", ""])
    for name, v in all_views.items():
        lines.append(f"- **`{name}`**: `{json.dumps(v['error_categories'], ensure_ascii=False)}`")
        for cat, exs in v.get("error_examples", {}).items():
            if exs:
                lines.append(f"  - `{cat}` sample: `{json.dumps(exs[:2], ensure_ascii=False)}`")

    if report["skipped_models"]:
        lines.extend(["", "## 5. Skipped Neural Models (Environment Blockers)", ""])
        for mk, err in report["skipped_models"].items():
            lines.append(f"- **`{mk}`**: `{err}`")

    if report["plots"]:
        lines.extend(["", "## 6. Generated Visualizations", ""])
        for p in report["plots"]:
            lines.append(f"- `{p}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hindi entity extraction and resolution.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--with-live-ner", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(config_path=args.config, with_live_ner=args.with_live_ner)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "entity_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    md = render_markdown_report(report)
    with open(RESULTS_DIR / "entity_benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
