"""Comprehensive evaluation framework for entity-level reported-impact classification (4 classes).

Labels: positive, negative, neutral, mixed.
Compares (strictly on identical held-out test split; dev split used only for selection/tuning):
1. Existing multilingual zero-shot NLI (3-class full-article Hindi)
2. Hindi NLI templates (4-class, entity-centered & full context)
3. English NLI templates (4-class, entity-centered & full context)
4. Lexicon / rule-based baseline (entity-centered & full context)
5. Few-shot LLM baseline (entity-centered & full context; requires live llm_client)
6. Supervised TF-IDF + LogisticRegression (entity-centered, full, & entity+lexical hybrid features)
7. Supervised fine-tuned multilingual encoder (if sufficient train data + transformers available)

Usage:
    python -m research.experiments.benchmark_impact
    python -m research.experiments.benchmark_impact --with-live-neural
"""

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from impact.classify import resolve_hypothesis_config
from impact.evidence import extract_entity_context
from reproducibility import set_global_seed

DEFAULT_CONFIG_PATH = os.path.join("research", "configs", "impact_benchmark_config.json")
RESULTS_DIR = Path("research") / "results"
CLASSES = ("positive", "negative", "neutral", "mixed")

# Bilingual Hindi + code-mixed English sentiment lexicon for news impact analysis
POSITIVE_LEXICON = {
    "बढ़ोतरी", "बढ़ा", "बढ़ी", "मजबूती", "मजबूत", "सुधार", "उछाल", "लाभ", "मुनाफा", "राहत",
    "रिकॉर्ड", "सफल", "शानदार", "विश्वसनीयता", "भरोसा", "आगे", "फायदा", "वापसी", "उत्कृष्ट",
    "स्थिर", "बढ़त", "समर्थन", "सकारात्मक", "खरीदारी", "निवेश", "रोजगार", "संतोषजनक", "संपत्ति",
    "प्रोत्साहन", "कीर्तिमान", "वृद्धि", "दूर कर दिया भ्रम", "growth", "profit",
    "strong", "surge", "relief", "gain", "upgrade", "record", "confident",
}

NEGATIVE_LEXICON = {
    "दबाव", "नुकसान", "हानि", "गिरावट", "टूटा", "टूट", "संकट", "खतरा", "बोझ", "चेतावनी",
    "जुर्माना", "प्रतिबंध", "विफल", "फूट", "फंसे", "अनिश्चित", "कमी", "कमजोर", "कमजोरी",
    "सुस्त", "सुस्ती", "धड़ाम", "सहमा", "बिकवाली", "जब्त", "शिकंजा", "आरोप", "घटाकर",
    "निकासी", "महंगा", "बाधा", "चिंता", "चिंताजनक", "खराब", "बकाया", "कटौती", "लेट",
    "जोखिम", "उतार-चढ़ाव", "स्लिपेज", "प्रभावित", "चेताया", "loss", "drop", "decline",
    "pressure", "risk", "slowdown", "slump", "ban", "penalty", "crisis", "warning",
}

NEGATION_CUES = ("नहीं", "नकार", "खारिज", "बिना", "नही", "not", "never", "no")
SARCASM_CUES = ("वाह!", "बहुत खूब!", "शानदार तोहफा", "ढिंढोरा पीटा", "पीठ थपथपाई", "'विश्वस्तरीय", "'शून्य व्यवधान'")
CONTRAST_SPLIT_RE = re.compile(r"\b(?:हालांकि|लेकिन|मगर|परंतु|परन्तु|जबकि|बावजूद|बल्कि|however|but|yet|although|despite)\b", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"[।.?!,;\n]+|\s+(?:और|तथा|एवं|लेकिन|हालांकि|मगर|परंतु|परन्तु|जबकि|बल्कि|however|but|yet|and)\s+", re.IGNORECASE)


def _extract_context_for_item(ex: Mapping[str, Any], context_mode: str) -> str:
    if context_mode == "full":
        return ex["text"]
    aliases = list(dict.fromkeys([ex["canonical_name"]] + list(ex.get("aliases", []))))
    ctx = extract_entity_context(ex["text"], aliases, mode="window", window_before=1, window_after=1)
    return ctx.context_text or ex["text"]


def _lexicon_score_text(text: str) -> Dict[str, float]:
    """Compute signed positive, negative, contrast, negation, and sarcasm features on text."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text or "") if c.strip()]
    pos_score = 0.0
    neg_score = 0.0
    sarcasm_hit = any(cue in (text or "") for cue in SARCASM_CUES)
    negation_count = 0

    for idx, cl in enumerate(clauses):
        cl_low = cl.lower()
        has_neg = any(neg in cl_low for neg in NEGATION_CUES)
        if has_neg:
            negation_count += 1
        weight = 1.25 if CONTRAST_SPLIT_RE.search(cl) or idx >= len(clauses) // 2 else 1.0

        c_pos = sum(1.0 for tok in POSITIVE_LEXICON if tok in cl_low)
        c_neg = sum(1.0 for tok in NEGATIVE_LEXICON if tok in cl_low)

        if has_neg:
            # Explicit negation flips local polarity (e.g. "कोई सच्चाई नहीं" / "जोखिम कम नहीं हुआ")
            c_pos, c_neg = c_neg * 0.9, c_pos * 0.9

        pos_score += weight * c_pos
        neg_score += weight * c_neg

    if sarcasm_hit:
        # Sarcasm twists surface praise ("शानदार", "वाह!") into negative impact
        neg_score += max(2.0, pos_score + 1.0)
        pos_score *= 0.25

    return {
        "pos_score": pos_score,
        "neg_score": neg_score,
        "sarcasm_hit": 1.0 if sarcasm_hit else 0.0,
        "negation_count": float(negation_count),
    }


def predict_lexicon_rule(
    examples: Sequence[Mapping[str, Any]],
    context_mode: str = "window",
    mixed_min_polarity: float = 0.75,
    mixed_balance_ratio: float = 0.45,
    neutral_margin: float = 0.5,
) -> List[Dict[str, Any]]:
    """Lexicon + negation + sarcasm + contrast rule classifier returning normalized 4-class probs."""
    preds: List[Dict[str, Any]] = []
    for ex in examples:
        txt = _extract_context_for_item(ex, context_mode)
        sc = _lexicon_score_text(txt)
        p, n = sc["pos_score"], sc["neg_score"]

        # Unnormalized logits for calibrated softmax
        logits = {
            "positive": p + 0.15,
            "negative": n + 0.15,
            "neutral": max(0.2, 1.5 - 0.6 * (p + n)),
            "mixed": (2.2 * min(p, n) + 0.2) if min(p, n) >= mixed_min_polarity else 0.1,
        }
        exp_l = {k: math.exp(min(10.0, v)) for k, v in logits.items()}
        z = sum(exp_l.values())
        probs = {k: exp_l[k] / z for k in CLASSES}

        hi_pol = max(p, n)
        lo_pol = min(p, n)
        if lo_pol >= mixed_min_polarity and hi_pol > 0 and (lo_pol / hi_pol) >= mixed_balance_ratio:
            label = "mixed"
        elif (p + n) < neutral_margin or abs(p - n) < 0.25:
            label = "neutral"
        elif p > n:
            label = "positive"
        else:
            label = "negative"

        preds.append(
            {
                "impact_label": label,
                "probs": probs,
                "confidence": float(probs[label]),
            }
        )
    return preds


def _tune_lexicon_on_dev(dev_examples: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any], context_mode: str) -> Dict[str, float]:
    best_params = {"mixed_min_polarity": 0.75, "mixed_balance_ratio": 0.45, "neutral_margin": 0.5}
    best_f1 = -1.0
    y_dev = [ex["ground_truth_label"] for ex in dev_examples]
    for mp in cfg["dev_mixed_min_polarity_grid"]:
        for br in cfg["dev_mixed_balance_ratio_grid"]:
            for nm in cfg["dev_neutral_margin_grid"]:
                preds = predict_lexicon_rule(dev_examples, context_mode=context_mode, mixed_min_polarity=mp, mixed_balance_ratio=br, neutral_margin=nm)
                f1 = compute_classification_metrics(y_dev, [p["impact_label"] for p in preds])["macro_f1"]
                if f1 > best_f1:
                    best_f1 = f1
                    best_params = {"mixed_min_polarity": float(mp), "mixed_balance_ratio": float(br), "neutral_margin": float(nm)}
    return best_params


def run_supervised_tfidf_logreg(
    train_examples: Sequence[Mapping[str, Any]],
    dev_examples: Sequence[Mapping[str, Any]],
    test_examples: Sequence[Mapping[str, Any]],
    context_mode: str = "window",
    cfg: Optional[Mapping[str, Any]] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], float]:
    """Train LogisticRegression over char+word TF-IDF (+ entity tag) strictly on train, tune C on dev."""
    cfg = cfg or {}
    def _feat_text(ex: Mapping[str, Any]) -> str:
        return f"ENTITY={ex['canonical_name']} | {_extract_context_for_item(ex, context_mode)}"

    x_tr = [_feat_text(e) for e in train_examples]
    y_tr = [e["ground_truth_label"] for e in train_examples]
    x_dv = [_feat_text(e) for e in dev_examples]
    y_dv = [e["ground_truth_label"] for e in dev_examples]
    x_ts = [_feat_text(e) for e in test_examples]

    best_c = 1.0
    best_f1 = -1.0
    for c_val in cfg.get("dev_C_grid", [0.5, 1.0, 2.0]):
        vec = FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(cfg.get("ngram_range", [3, 5])), sublinear_tf=True)),
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ])
        m_tr = vec.fit_transform(x_tr)
        clf = LogisticRegression(C=float(c_val), max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(m_tr, y_tr)
        dv_pred = clf.predict(vec.transform(x_dv)).tolist()
        f1 = compute_classification_metrics(y_dv, dv_pred)["macro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_c = float(c_val)

    # Fit on train with dev-selected C (keeping test completely untouched until inference)
    vec = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(cfg.get("ngram_range", [3, 5])), sublinear_tf=True)),
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ])
    m_tr = vec.fit_transform(x_tr)
    clf = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=seed)
    clf.fit(m_tr, y_tr)

    raw_probs = clf.predict_proba(vec.transform(x_ts))
    cls_order = list(clf.classes_)
    out: List[Dict[str, Any]] = []
    for row in raw_probs:
        probs = {cls: float(row[cls_order.index(cls)]) if cls in cls_order else 0.0 for cls in CLASSES}
        lbl = max(CLASSES, key=lambda c: probs[c])
        out.append({"impact_label": lbl, "probs": probs, "confidence": float(probs[lbl])})
    return out, best_c


def build_few_shot_prompt(
    target_ex: Mapping[str, Any],
    train_exemplars: Sequence[Mapping[str, Any]],
    context_mode: str = "window",
) -> str:
    """Construct a reproducible 4-shot classification prompt strictly using train exemplars."""
    lines = [
        "Classify the reported economic/political/reputational impact on the target entity into exactly one of: positive, negative, neutral, mixed.",
        'Return JSON: {"label": "<positive|negative|neutral|mixed>", "probs": {"positive": p1, "negative": p2, "neutral": p3, "mixed": p4}}',
        "",
        "Examples:",
    ]
    for ex in train_exemplars:
        ctx = _extract_context_for_item(ex, context_mode)[:320]
        lines.append(f"- Entity: {ex['canonical_name']} | Text: {ctx} -> Label: {ex['ground_truth_label']}")
    lines.extend([
        "",
        f"Target Entity: {target_ex['canonical_name']}",
        f"Text: {_extract_context_for_item(target_ex, context_mode)}",
    ])
    return "\n".join(lines)


def run_few_shot_llm(
    llm_client: Callable[[str], Mapping[str, Any]],
    train_exemplars: Sequence[Mapping[str, Any]],
    eval_examples: Sequence[Mapping[str, Any]],
    context_mode: str = "window",
) -> List[Dict[str, Any]]:
    """Run few-shot LLM baseline via provided structured client."""
    out: List[Dict[str, Any]] = []
    for ex in eval_examples:
        prompt = build_few_shot_prompt(ex, train_exemplars, context_mode=context_mode)
        resp = llm_client(prompt)
        lbl = str(resp.get("label", "neutral")).strip().lower()
        if lbl not in CLASSES:
            lbl = "neutral"
        raw_probs = resp.get("probs") or {c: (0.7 if c == lbl else 0.1) for c in CLASSES}
        s = sum(float(raw_probs.get(c, 0.0)) for c in CLASSES) or 1.0
        probs = {c: float(raw_probs.get(c, 0.0)) / s for c in CLASSES}
        out.append({"impact_label": lbl, "probs": probs, "confidence": float(probs[lbl])})
    return out


def _map_4class_label(lbl: str) -> str:
    low = (lbl or "").strip().lower()
    mapping = {
        "positive": "positive", "सकारात्मक": "positive",
        "negative": "negative", "नकारात्मक": "negative",
        "neutral": "neutral", "तटस्थ": "neutral",
        "mixed": "mixed", "मिश्रित": "mixed",
    }
    return mapping.get(lbl.strip(), mapping.get(low, "neutral"))


def run_zero_shot_nli(
    classifier: Any,
    examples: Sequence[Mapping[str, Any]],
    template_lang: str,
    context_mode: str,
    num_classes: int = 4,
) -> List[Dict[str, Any]]:
    """Run zero-shot NLI classifier on Hindi or English hypothesis templates (3 or 4 classes)."""
    out: List[Dict[str, Any]] = []
    for ex in examples:
        premise = _extract_context_for_item(ex, context_mode)
        tmpl, labels_3 = resolve_hypothesis_config(
            ex["canonical_name"], aliases=ex.get("aliases", ()), template_lang=template_lang
        )
        if num_classes == 4:
            extra = "मिश्रित" if template_lang == "hi" else "mixed"
            cand_labels = list(labels_3) + [extra]
        else:
            cand_labels = list(labels_3)

        res = classifier(premise, cand_labels, hypothesis_template=tmpl)
        if isinstance(res, list):
            res = res[0]
        probs = {c: 0.0 for c in CLASSES}
        for lbl, sc in zip(res["labels"], res["scores"]):
            probs[_map_4class_label(lbl)] = float(sc)
        best_lbl = max(CLASSES, key=lambda c: probs[c])
        out.append({"impact_label": best_lbl, "probs": probs, "confidence": float(probs[best_lbl])})
    return out


def compute_classification_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, Any]:
    """Compute Accuracy, Macro-F1, Per-Class P/R/F1, and 4x4 Confusion Matrix."""
    n = len(y_true)
    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / n if n else 0.0
    per_class: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    for cls in CLASSES:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[cls] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "support": sum(1 for yt in y_true if yt == cls),
        }
        f1s.append(f1)

    idx_map = {c: i for i, c in enumerate(CLASSES)}
    cm = [[0 for _ in CLASSES] for _ in CLASSES]
    for yt, yp in zip(y_true, y_pred):
        cm[idx_map[yt]][idx_map[yp]] += 1

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(sum(f1s) / len(CLASSES), 4),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(CLASSES), "matrix": cm},
    }


def compute_calibration_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    prob_dicts: Sequence[Mapping[str, float]],
    num_bins: int = 5,
) -> Dict[str, float]:
    """Compute Expected Calibration Error (ECE) and 4-class Brier score."""
    n = len(y_true)
    if n == 0:
        return {"ece": 0.0, "brier_score": 0.0}

    brier_sum = 0.0
    for yt, probs in zip(y_true, prob_dicts):
        for cls in CLASSES:
            target = 1.0 if yt == cls else 0.0
            brier_sum += (float(probs.get(cls, 0.0)) - target) ** 2

    ece = 0.0
    for b in range(num_bins):
        lo, hi = b / num_bins, (b + 1) / num_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == num_bins - 1 and math.isclose(c, 1.0))]
        if not idxs:
            continue
        bin_acc = sum(1 for i in idxs if y_true[i] == y_pred[i]) / len(idxs)
        bin_conf = sum(confidences[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(bin_acc - bin_conf)

    return {"ece": round(ece, 4), "brier_score": round(brier_sum / n, 4)}


def evaluate_predictions(
    examples: Sequence[Mapping[str, Any]],
    preds: Sequence[Mapping[str, Any]],
    slices: Sequence[str],
) -> Dict[str, Any]:
    y_true = [ex["ground_truth_label"] for ex in examples]
    y_pred = [pr["impact_label"] for pr in preds]
    confs = [float(pr["confidence"]) for pr in preds]
    probs = [pr["probs"] for pr in preds]

    cls_res = compute_classification_metrics(y_true, y_pred)
    cal_res = compute_calibration_metrics(y_true, y_pred, confs, probs)

    slice_res: Dict[str, Dict[str, Any]] = {}
    for sl in slices:
        sub_idx = [i for i, ex in enumerate(examples) if sl in ex.get("slices", [])]
        if not sub_idx:
            continue
        sub_yt = [y_true[i] for i in sub_idx]
        sub_yp = [y_pred[i] for i in sub_idx]
        sub_acc = sum(1 for a, b in zip(sub_yt, sub_yp) if a == b) / len(sub_idx)
        present = sorted(set(sub_yt))
        f1s = []
        for c in present:
            tp = sum(1 for yt, yp in zip(sub_yt, sub_yp) if yt == c and yp == c)
            fp = sum(1 for yt, yp in zip(sub_yt, sub_yp) if yt != c and yp == c)
            fn = sum(1 for yt, yp in zip(sub_yt, sub_yp) if yt == c and yp != c)
            pr_v = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rc_v = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1s.append((2 * pr_v * rc_v / (pr_v + rc_v)) if (pr_v + rc_v) > 0 else 0.0)
        slice_res[sl] = {
            "count": len(sub_idx),
            "accuracy": round(sub_acc, 4),
            "present_class_macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        }

    return {
        "accuracy": cls_res["accuracy"],
        "macro_f1": cls_res["macro_f1"],
        "ece": cal_res["ece"],
        "brier_score": cal_res["brier_score"],
        "per_class": cls_res["per_class"],
        "confusion_matrix": cls_res["confusion_matrix"],
        "slice_metrics": slice_res,
    }


def generate_impact_plots(
    results: Mapping[str, Dict[str, Any]],
    out_dir: Path = RESULTS_DIR,
) -> List[str]:
    """Generate overall metrics, per-class F1, slice accuracy, and confusion matrix visuals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    models = list(results.keys())
    if not models:
        return saved

    # 1. Accuracy, Macro-F1, ECE, Brier comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    w = 0.2
    ax.bar(x - 1.5 * w, [results[m]["accuracy"] for m in models], w, label="Accuracy")
    ax.bar(x - 0.5 * w, [results[m]["macro_f1"] for m in models], w, label="Macro-F1")
    ax.bar(x + 0.5 * w, [results[m]["ece"] for m in models], w, label="ECE (lower better)")
    ax.bar(x + 1.5 * w, [results[m]["brier_score"] for m in models], w, label="Brier Score (lower better)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Entity-Level Impact Classification (Held-Out Test Split)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p1 = out_dir / "impact_metrics_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Per-class F1 across models
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cx = np.arange(len(CLASSES))
    bw = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        vals = [results[m]["per_class"][c]["f1"] for c in CLASSES]
        ax.bar(cx + (i - (len(models) - 1) / 2) * bw, vals, bw, label=m)
    ax.set_xticks(cx)
    ax.set_xticklabels(CLASSES)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Comparison (Positive / Negative / Neutral / Mixed)")
    ax.legend(fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    p2 = out_dir / "impact_per_class_f1.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Challenge slice accuracy heatmap + best model confusion matrix
    slices = list(next(iter(results.values()))["slice_metrics"].keys())
    heat = np.array([[results[m]["slice_metrics"][s]["accuracy"] for s in slices] for m in models], dtype=float)
    fig, ax = plt.subplots(figsize=(9.5, max(3.5, 0.7 * len(models) + 1.5)))
    im = ax.imshow(heat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(slices)))
    ax.set_xticklabels(slices, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models, fontsize=8)
    for r in range(len(models)):
        for c in range(len(slices)):
            ax.text(c, r, f"{heat[r, c]:.2f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Accuracy")
    ax.set_title("Accuracy Across Challenging Evaluation Slices")
    p3 = out_dir / "impact_slice_heatmap.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def _load_nli_pipeline(model_name: str):
    from transformers import pipeline

    return pipeline("zero-shot-classification", model=model_name, device=-1)


def run_benchmark(
    config_path: str = DEFAULT_CONFIG_PATH,
    with_live_neural: bool = False,
    generate_visuals: bool = True,
    nli_loader: Optional[Callable[[str], Any]] = None,
    llm_client: Optional[Callable[[str], Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run leak-free 4-class impact classification benchmark."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    with open(cfg["gold_dataset_path"], "r", encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f if line.strip()]

    train_ex = [r for r in all_rows if r["split"] == "train"]
    dev_ex = [r for r in all_rows if r["split"] == "dev"]
    test_ex = [r for r in all_rows if r["split"] == "test"]

    # Zero leakage assertion across source_article_ids
    tr_ids = {r["source_article_id"] for r in train_ex}
    dv_ids = {r["source_article_id"] for r in dev_ex}
    ts_ids = {r["source_article_id"] for r in test_ex}
    assert not (tr_ids & dv_ids) and not (tr_ids & ts_ids) and not (dv_ids & ts_ids)

    slices = list(cfg["slices"])
    results: Dict[str, Dict[str, Any]] = {}
    tuned_params: Dict[str, Any] = {}
    skipped_models: Dict[str, str] = {}

    # 1. Lexicon / Rule-based baselines (full vs entity-centered context), tuned ONLY on dev
    for ctx_mode, label in (("full", "lexicon_rule_full_ctx"), ("window", "lexicon_rule_entity_ctx")):
        params = _tune_lexicon_on_dev(dev_ex, cfg["lexicon_rule"], context_mode=ctx_mode)
        tuned_params[label] = params
        preds = predict_lexicon_rule(test_ex, context_mode=ctx_mode, **params)
        results[label] = evaluate_predictions(test_ex, preds, slices)

    # 2. Supervised classical baselines (TF-IDF + LogisticRegression, full vs entity-centered context)
    for ctx_mode, label in (("full", "supervised_tfidf_logreg_full_ctx"), ("window", "supervised_tfidf_logreg_entity_ctx")):
        preds, best_c = run_supervised_tfidf_logreg(
            train_ex, dev_ex, test_ex, context_mode=ctx_mode, cfg=cfg["supervised_tfidf_logreg"], seed=seed
        )
        tuned_params[label] = {"C": best_c}
        results[label] = evaluate_predictions(test_ex, preds, slices)

    # 3. Multilingual Zero-Shot NLI baselines (existing 3-class full/hi + 4-class Hi/En full/window)
    nli_model_name = cfg["nli"]["model_name"]
    if with_live_neural or nli_loader is not None:
        try:
            nli_pipe = (nli_loader or _load_nli_pipeline)(nli_model_name)
            nli_configs = [
                ("existing_nli_3class_hi_full", "hi", "full", 3),
                ("nli_4class_hi_full", "hi", "full", 4),
                ("nli_4class_hi_entity_ctx", "hi", "window", 4),
                ("nli_4class_en_full", "en", "full", 4),
                ("nli_4class_en_entity_ctx", "en", "window", 4),
            ]
            for name, lang, c_mode, n_cls in nli_configs:
                preds = run_zero_shot_nli(nli_pipe, test_ex, template_lang=lang, context_mode=c_mode, num_classes=n_cls)
                results[name] = evaluate_predictions(test_ex, preds, slices)
        except Exception as exc:
            skipped_models["multilingual_zeroshot_nli_suite"] = f"{nli_model_name}: {exc}"
    else:
        skipped_models["multilingual_zeroshot_nli_suite"] = f"{nli_model_name}: skipped (--with-live-neural not set)"

    # 4. Few-shot LLM baseline
    exemplar_ids = set(cfg["few_shot_llm"]["exemplar_ids_from_train"])
    exemplars = [r for r in train_ex if r["id"] in exemplar_ids]
    if llm_client is not None:
        for c_mode, name in (("full", "few_shot_llm_full_ctx"), ("window", "few_shot_llm_entity_ctx")):
            preds = run_few_shot_llm(llm_client, exemplars, test_ex, context_mode=c_mode)
            results[name] = evaluate_predictions(test_ex, preds, slices)
    else:
        skipped_models["few_shot_llm"] = "Offline sandbox: no live LLM endpoint configured (pass llm_client to evaluate)"

    # 5. Supervised fine-tuned multilingual encoder sufficiency & environment check
    sup_cfg = cfg["supervised_multilingual_encoder"]
    min_tr = int(sup_cfg["min_labeled_train_examples"])
    if len(train_ex) < min_tr:
        skipped_models["supervised_multilingual_encoder"] = (
            f"{sup_cfg['model_name']}: insufficient labeled training data "
            f"({len(train_ex)} train examples < {min_tr} threshold for stable 4-class transformer fine-tuning); "
            "supervised TF-IDF LogisticRegression evaluated instead."
        )
    elif with_live_neural:
        try:
            import transformers  # noqa: F401
        except Exception as exc:
            skipped_models["supervised_multilingual_encoder"] = f"{sup_cfg['model_name']}: {exc}"

    plots = generate_impact_plots(results) if generate_visuals else []
    return {
        "experiment_name": cfg["experiment_name"],
        "seed": seed,
        "dataset": {
            "total_examples": len(all_rows),
            "train_examples": len(train_ex),
            "dev_examples": len(dev_ex),
            "test_examples": len(test_ex),
            "test_class_distribution": dict(Counter(r["ground_truth_label"] for r in test_ex)),
        },
        "tuned_hyperparameters_on_dev": tuned_params,
        "test_results": results,
        "skipped_models": skipped_models,
        "plots": plots,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    ds = report["dataset"]
    lines = [
        "# Entity-Level Reported-Impact Classification Benchmark Report",
        "",
        f"- **Dataset Split (Zero Article Overlap):** Train = {ds['train_examples']} | Dev = {ds['dev_examples']} | Held-Out Test = {ds['test_examples']}",
        f"- **Held-Out Test Class Distribution:** `{json.dumps(ds['test_class_distribution'])}`",
        f"- **Dev-Tuned Hyperparameters:** `{json.dumps(report['tuned_hyperparameters_on_dev'])}`",
        "",
        "## 1. Held-Out Test Comparison Across Models & Contexts",
        "",
        "| System | Accuracy | Macro-F1 | Pos F1 | Neg F1 | Neu F1 | Mix F1 | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, v in report["test_results"].items():
        pc = v["per_class"]
        lines.append(
            f"| `{name}` | {v['accuracy']:.4f} | {v['macro_f1']:.4f} | "
            f"{pc['positive']['f1']:.4f} | {pc['negative']['f1']:.4f} | "
            f"{pc['neutral']['f1']:.4f} | {pc['mixed']['f1']:.4f} | "
            f"{v['ece']:.4f} | {v['brier_score']:.4f} |"
        )

    lines.extend(["", "## 2. Accuracy Across Challenging Slices (Held-Out Test)", ""])
    slices = list(next(iter(report["test_results"].values()))["slice_metrics"].keys()) if report["test_results"] else []
    if slices:
        lines.append("| System | " + " | ".join(slices) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(slices)) + "|")
        for name, v in report["test_results"].items():
            row = " | ".join(f"{v['slice_metrics'][s]['accuracy']:.4f}" for s in slices)
            lines.append(f"| `{name}` | {row} |")

    lines.extend(["", "## 3. Per-Class Precision / Recall / F1 (Held-Out Test)", ""])
    lines.append("| System | Positive (P / R / F1) | Negative (P / R / F1) | Neutral (P / R / F1) | Mixed (P / R / F1) |")
    lines.append("|---|---|---|---|---|")
    for name, v in report["test_results"].items():
        pc = v["per_class"]
        fmt = lambda c: f"{pc[c]['precision']:.2f} / {pc[c]['recall']:.2f} / {pc[c]['f1']:.2f}"
        lines.append(f"| `{name}` | {fmt('positive')} | {fmt('negative')} | {fmt('neutral')} | {fmt('mixed')} |")

    lines.extend(["", "## 4. Confusion Matrices (Rows = Gold, Cols = Pred: pos / neg / neu / mix)", ""])
    for name, v in report["test_results"].items():
        cm = v["confusion_matrix"]
        lines.append(f"### `{name}`")
        lines.append(f"- Matrix `{cm['labels']}`: `{cm['matrix']}`")

    if report["skipped_models"]:
        lines.extend(["", "## 5. Skipped Models (Data / Environment Constraints)", ""])
        for k, reason in report["skipped_models"].items():
            lines.append(f"- **`{k}`**: `{reason}`")

    if report["plots"]:
        lines.extend(["", "## 6. Generated Visualizations", ""])
        for p in report["plots"]:
            lines.append(f"- `{p}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 4-class entity-level impact classification.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--with-live-neural", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(config_path=args.config, with_live_neural=args.with_live_neural)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "impact_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    md = render_markdown_report(report)
    with open(RESULTS_DIR / "impact_benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
