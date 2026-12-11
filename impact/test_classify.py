"""Unit tests for entity-conditioned NLI and impact evaluation utilities."""

import unittest
from types import SimpleNamespace

from impact.classify import (
    classify_texts_for_entity,
    resolve_hypothesis_config,
    select_representative_outlet_impacts,
)
from research.experiments.evaluate_impact import (
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_intensity_metrics,
    run_impact_ablation,
)


class TestClassifyPerOutlet(unittest.TestCase):
    def test_select_representative_outlet_impacts_collapses_url_variants(self):
        posts = [
            SimpleNamespace(post_id=101, source_id="https://m.bbc.co.uk/hindi/1", source_type="news"),
            SimpleNamespace(post_id=102, source_id="https://www.bbc.com/hindi/2", source_type="news"),
            SimpleNamespace(post_id=103, source_id="https://hindi.news18.com/a", source_type="news", outlet="news18.com"),
        ]
        results = [
            {"labels": ["सकारात्मक"], "scores": [0.72]},
            {"labels": ["सकारात्मक"], "scores": [0.91]},
            {"labels": ["नकारात्मक"], "scores": [0.85]},
        ]
        selected = select_representative_outlet_impacts(posts, results)
        self.assertEqual(len(selected), 2)
        by_outlet = {outlet: (post.post_id, res["scores"][0]) for post, outlet, res in selected}
        self.assertEqual(by_outlet["bbc.com"], (102, 0.91))
        self.assertEqual(by_outlet["news18.com"], (103, 0.85))

    def test_resolve_hypothesis_config_hindi_and_english(self):
        hi_tpl, hi_labels = resolve_hypothesis_config(
            "Reserve Bank of India", aliases=["RBI", "आरबीआई"], template_lang="hi"
        )
        self.assertEqual(hi_tpl, "इस घटना का आरबीआई पर {} प्रभाव है।")
        self.assertEqual(hi_labels, ["सकारात्मक", "नकारात्मक", "तटस्थ"])

        en_tpl, en_labels = resolve_hypothesis_config(
            "Reserve Bank of India", aliases=["RBI", "आरबीआई"], template_lang="en"
        )
        self.assertEqual(en_tpl, "This event has a {} impact on Reserve Bank of India.")
        self.assertEqual(en_labels, ["positive", "negative", "neutral"])

    def test_classify_texts_for_entity_modes_and_evidence(self):
        captured = []

        def _stub_classifier(premises, candidate_labels, hypothesis_template, batch_size=8):
            captured.append((premises, candidate_labels, hypothesis_template))
            return [
                {"labels": [candidate_labels[1], candidate_labels[2], candidate_labels[0]], "scores": [0.82, 0.12, 0.06]}
                for _ in premises
            ]

        article = (
            "कच्चे तेल से ओएनजीसी को बड़ा लाभ हुआ। "
            "जेट ईंधन महंगा होने से विमानन क्षेत्र की लागत बढ़ी है। "
            "आईटी सेक्टर अप्रभावित रहा।"
        )
        out = classify_texts_for_entity(
            classifier=_stub_classifier,
            texts=[article],
            canonical_name="Aviation Sector",
            aliases=["विमानन", "एविएशन"],
            context_mode="target_sentence",
            template_lang="hi",
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["impact_label"], "negative")
        self.assertAlmostEqual(out[0]["confidence"], 0.82, places=4)
        self.assertAlmostEqual(out[0]["sentiment_score"], -0.76, places=4)
        self.assertEqual(out[0]["evidence_sentence"], "जेट ईंधन महंगा होने से विमानन क्षेत्र की लागत बढ़ी है।")
        self.assertNotIn("ओएनजीसी", captured[0][0][0])

    def test_impact_metrics_and_ablation_wiring(self):
        cls = compute_classification_metrics(
            ["positive", "negative", "neutral"],
            ["positive", "negative", "neutral"],
        )
        self.assertEqual(cls["macro_f1"], 1.0)
        cal = compute_calibration_metrics(
            ["positive", "negative"],
            ["positive", "negative"],
            [0.9, 0.8],
            [
                {"positive": 0.9, "negative": 0.05, "neutral": 0.05},
                {"positive": 0.1, "negative": 0.8, "neutral": 0.1},
            ],
        )
        self.assertAlmostEqual(cal["ece"], 0.15, places=4)
        inten = compute_intensity_metrics(
            [0.8, -0.8],
            [0.85, -0.7],
            [
                {"positive": 0.9, "negative": 0.05, "neutral": 0.05},
                {"positive": 0.1, "negative": 0.8, "neutral": 0.1},
            ],
        )
        self.assertLess(inten["mae"], 0.1)

        def _dummy_clf(premises, candidate_labels, hypothesis_template, batch_size=8):
            return [{"labels": list(candidate_labels), "scores": [0.7, 0.2, 0.1]} for _ in premises]

        ablation = run_impact_ablation(_dummy_clf)
        self.assertEqual(ablation["num_examples"], 24)
        self.assertEqual(
            set(ablation["conditions"].keys()),
            {"full_hi", "target_sentence_hi", "window_hi", "full_en", "target_sentence_en", "window_en"},
        )


if __name__ == "__main__":
    unittest.main()
