"""Unit tests for the 4-class entity-level impact classification benchmark."""

import unittest

from research.experiments.benchmark_impact import (
    compute_calibration_metrics,
    compute_classification_metrics,
    evaluate_predictions,
    predict_lexicon_rule,
    render_markdown_report,
    run_benchmark,
)


class TestImpactMetricsAndRules(unittest.TestCase):
    def test_4class_metrics_confusion_and_calibration(self):
        y_true = ["positive", "negative", "neutral", "mixed"]
        y_pred = ["positive", "negative", "neutral", "mixed"]
        confs = [0.9, 0.9, 0.9, 0.9]
        probs = [{c: (0.9 if c == y else 0.1 / 3) for c in ("positive", "negative", "neutral", "mixed")} for y in y_true]

        cm = compute_classification_metrics(y_true, y_pred)
        cal = compute_calibration_metrics(y_true, y_pred, confs, probs)
        self.assertAlmostEqual(cm["accuracy"], 1.0)
        self.assertAlmostEqual(cm["macro_f1"], 1.0)
        self.assertEqual(cm["confusion_matrix"]["matrix"], [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.assertAlmostEqual(cal["ece"], 0.1, places=4)
        self.assertLess(cal["brier_score"], 0.02)

    def test_lexicon_handles_negation_and_sarcasm(self):
        neg_rev = [{"text": "एचडीएफसी बैंक में नकदी संकट की खबरों में कोई सच्चाई नहीं है और मजबूत सुधार हुआ।", "canonical_name": "HDFC Bank", "aliases": ["एचडीएफसी बैंक"]}]
        sarc = [{"text": "वाह! रेलवे ने अपनी 'विश्वस्तरीय समयबद्धता' का ढिंढोरा पीटा।", "canonical_name": "Indian Railways", "aliases": ["रेलवे"]}]
        p_rev = predict_lexicon_rule(neg_rev, context_mode="window")
        p_sar = predict_lexicon_rule(sarc, context_mode="window")
        self.assertEqual(p_rev[0]["impact_label"], "positive")
        self.assertEqual(p_sar[0]["impact_label"], "negative")


class TestImpactBenchmarkIntegration(unittest.TestCase):
    def test_all_pipelines_with_injected_nli_and_llm_no_leakage(self):
        def fake_nli(premise: str, candidate_labels, hypothesis_template: str):
            # Produce deterministic scores favoring entity-centered windows with 4 classes
            is_4class = len(candidate_labels) == 4
            if "बढ़त" in premise or "सुधार" in premise or "उछाल" in premise:
                top_idx = 0
            elif "मिश्रित" in premise or ("बढ़ी" in premise and "दबाव" in premise) or ("लेकिन" in premise and is_4class):
                top_idx = 3 if is_4class else 2
            elif "गिरावट" in premise or "नुकसान" in premise or "वाह!" in premise:
                top_idx = 1
            else:
                top_idx = 2
            scores = [0.1] * len(candidate_labels)
            scores[top_idx] = 0.7
            rem = 0.3 / max(1, len(candidate_labels) - 1)
            scores = [0.7 if i == top_idx else rem for i in range(len(candidate_labels))]
            pairs = sorted(zip(candidate_labels, scores), key=lambda x: x[1], reverse=True)
            return {"labels": [p[0] for p in pairs], "scores": [p[1] for p in pairs]}

        def fake_llm(prompt: str):
            if "वाह!" in prompt or "दबाव" in prompt:
                return {"label": "negative", "probs": {"positive": 0.1, "negative": 0.7, "neutral": 0.1, "mixed": 0.1}}
            return {"label": "neutral", "probs": {"positive": 0.1, "negative": 0.1, "neutral": 0.7, "mixed": 0.1}}

        report = run_benchmark(
            with_live_neural=True,
            generate_visuals=False,
            nli_loader=lambda _m: fake_nli,
            llm_client=fake_llm,
        )
        self.assertEqual(report["dataset"]["test_examples"], 28)
        for key in (
            "lexicon_rule_full_ctx",
            "lexicon_rule_entity_ctx",
            "supervised_tfidf_logreg_full_ctx",
            "supervised_tfidf_logreg_entity_ctx",
            "existing_nli_3class_hi_full",
            "nli_4class_hi_full",
            "nli_4class_hi_entity_ctx",
            "nli_4class_en_full",
            "nli_4class_en_entity_ctx",
            "few_shot_llm_full_ctx",
            "few_shot_llm_entity_ctx",
        ):
            self.assertIn(key, report["test_results"])
        self.assertEqual(report["test_results"]["existing_nli_3class_hi_full"]["per_class"]["mixed"]["f1"], 0.0)
        self.assertIn("supervised_multilingual_encoder", report["skipped_models"])
        md = render_markdown_report(report)
        self.assertIn("Per-Class Precision / Recall / F1", md)


if __name__ == "__main__":
    unittest.main()
