"""Compare entity extraction modes: A. NER-only, B. Dict-only, C. Hybrid.

Usage:
    python -m research.experiments.evaluate_entities
    python -m research.experiments.evaluate_entities --with-live-ner
"""

import argparse
import json
import os
from typing import Any, Dict, List, Set, Tuple

from entities.extract import (
    DICT_FILE,
    compile_alias_matcher,
    extract_entities_from_texts,
)

DEFAULT_BENCHMARK_PATH = os.path.join("research", "datasets", "ner_benchmark.json")


def load_offline_alias_index(dict_path: str = DICT_FILE) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build deterministic alias -> id and id -> canonical_name maps from entity_dict.json."""
    with open(dict_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    alias_to_id: Dict[str, int] = {}
    id_to_name: Dict[int, str] = {}
    for idx, item in enumerate(data, start=1):
        id_to_name[idx] = item["canonical_name"]
        for al in item["aliases"]:
            key = al.strip().lower()
            if key not in alias_to_id:
                alias_to_id[key] = idx
    return alias_to_id, id_to_name


def compute_set_metrics(gt_sets: List[Set[str]], pred_sets: List[Set[str]]) -> Dict[str, float]:
    """Compute micro Precision, Recall, F1, and false-positive count across examples."""
    tp = fp = fn = 0
    for gt, pr in zip(gt_sets, pred_sets):
        tp += len(gt & pr)
        fp += len(pr - gt)
        fn += len(gt - pr)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def run_entity_comparison(
    benchmark_path: str = DEFAULT_BENCHMARK_PATH,
    with_live_ner: bool = False,
) -> Dict[str, Any]:
    """Run A (NER-only), B (Dict-only), and C (Hybrid) evaluation."""
    with open(benchmark_path, "r", encoding="utf-8") as f:
        examples = json.load(f)

    alias_map, id_to_name = load_offline_alias_index()
    matcher = compile_alias_matcher(alias_map)
    gt_sets = [set(ex["gt_entities"]) for ex in examples]

    # Pre-annotated standard PER/ORG/LOC NER span proxy (models IndicNER coverage gaps on Macro/Sector)
    span_lookup = {ex["text"]: ex.get("ner_spans", []) for ex in examples}

    def _annotated_ner_proxy(inputs):
        if isinstance(inputs, str):
            return span_lookup.get(inputs, [])
        return [span_lookup.get(t, []) for t in inputs]

    report: Dict[str, Any] = {
        "num_examples": len(examples),
        "dictionary_entities": len(id_to_name),
        "modes": {},
    }

    for mode_name in ("ner_only", "dict_only", "hybrid"):
        pred_sets: List[Set[str]] = []
        for ex in examples:
            eids, _, _ = extract_entities_from_texts(
                texts=[ex["text"]],
                alias_map=alias_map,
                mode=mode_name,
                ner_pipeline=_annotated_ner_proxy if mode_name != "dict_only" else None,
                compiled_matcher=matcher,
            )
            pred_sets.append({id_to_name[eid] for eid in eids})
        label = f"{mode_name}_ner_proxy" if mode_name != "dict_only" else "dict_only_live"
        report["modes"][label] = compute_set_metrics(gt_sets, pred_sets)

    if with_live_ner:
        try:
            from entities.extract import _load_ner_pipeline

            live_ner = _load_ner_pipeline()
            for mode_name in ("ner_only", "hybrid"):
                pred_sets = []
                for ex in examples:
                    eids, _, _ = extract_entities_from_texts(
                        texts=[ex["text"]],
                        alias_map=alias_map,
                        mode=mode_name,
                        ner_pipeline=live_ner,
                        compiled_matcher=matcher,
                    )
                    pred_sets.append({id_to_name[eid] for eid in eids})
                report["modes"][f"{mode_name}_live"] = compute_set_metrics(gt_sets, pred_sets)
        except Exception as exc:
            report["live_ner_error"] = str(exc)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare NER-only, Dict-only, and Hybrid entity extraction.")
    parser.add_argument("--input", default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--with-live-ner", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_entity_comparison(args.input, with_live_ner=args.with_live_ner), indent=2))
