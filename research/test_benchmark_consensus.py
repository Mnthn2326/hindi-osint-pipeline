"""Unit tests for the standardized Sacred Consensus vs. Truth Discovery benchmark."""

import math
import unittest
from datetime import datetime, timedelta

from research.baselines.truth_discovery import (
    CLASSES_4,
    run_confidence_weighted_voting,
    run_crh,
    run_dawid_skene,
    run_majority_voting,
    run_sacred_consensus_v1,
    run_sacred_consensus_v2,
    run_truthfinder,
)
from research.experiments.benchmark_consensus import (
    evaluate_method_on_stream,
    generate_regime_stream,
)


class TestStandardizedBaselines(unittest.TestCase):
    def _build_missingness_stream(self):
        # 8 events with a reliable core ('auth_0', 'auth_1'), an inverted adversary, and missing obs
        t0 = datetime(2026, 11, 1, 9, 0, 0)
        gt = ["positive", "negative", "positive", "neutral", "negative", "positive", "neutral", "positive"]
        items = []
        for idx, y in enumerate(gt):
            inv = "negative" if y == "positive" else ("positive" if y == "negative" else "negative")
            obs = [
                {"outlet": "auth_0", "label": y, "confidence": 0.88, "text": f"स्वतंत्र रिपोर्ट {idx}"},
                {"outlet": "adv_0", "label": inv, "confidence": 0.96, "text": f"भ्रामक खबर {idx}"},
            ]
            if idx % 2 == 0:
                obs.append({"outlet": "auth_1", "label": y, "confidence": 0.85, "text": f"विश्लेषण {idx}"})
            items.append(
                {
                    "event_id": idx + 1,
                    "entity_id": 1,
                    "timestamp": t0 + timedelta(days=idx),
                    "ground_truth_consensus": y,
                    "ground_truth_signed": 0.85 if y == "positive" else (-0.85 if y == "negative" else 0.0),
                    "observations": obs,
                }
            )
        return items

    def test_all_seven_methods_output_valid_standardized_predictions(self):
        items = self._build_missingness_stream()
        methods = [
            lambda x: run_majority_voting(x),
            lambda x: run_confidence_weighted_voting(x),
            lambda x: run_dawid_skene(x),
            lambda x: run_truthfinder(x),
            lambda x: run_crh(x),
            lambda x: run_sacred_consensus_v1(x)[0],
            lambda x: run_sacred_consensus_v2(x)[0],
        ]
        for fn in methods:
            preds = fn(items)
            self.assertEqual(len(preds), len(items))
            for p in preds:
                self.assertIn(p.predicted_label, CLASSES_4)
                self.assertTrue(-1.0 <= p.predicted_score <= 1.0)
                total_p = sum(p.class_probs[c] for c in CLASSES_4)
                self.assertAlmostEqual(total_p, 1.0, places=5)

    def test_dawid_skene_recovers_against_inverted_adversary(self):
        items = self._build_missingness_stream()
        preds = run_dawid_skene(items)
        acc = sum(1 for it, p in zip(items, preds) if it["ground_truth_consensus"] == p.predicted_label) / len(items)
        self.assertGreaterEqual(acc, 0.75)

    def test_sc_variants_discount_duplicated_wire_spam(self):
        t0 = datetime(2026, 11, 1, 9, 0, 0)
        wire_text = "नई दिल्ली: एक समान कॉपी की गई वायर रिपोर्ट जिसका असर नकारात्मक बताया गया है।"
        items = [
            {
                "event_id": 1,
                "entity_id": 1,
                "timestamp": t0,
                "ground_truth_consensus": "positive",
                "ground_truth_signed": 0.85,
                "observations": [
                    {"outlet": "reputable_a", "label": "positive", "confidence": 0.90, "text": "स्वतंत्र आर्थिक समीक्षा सकारात्मक"},
                    {"outlet": "reputable_b", "label": "positive", "confidence": 0.88, "text": "बाजार में मजबूती का विश्लेषण"},
                    {"outlet": "wire_1", "label": "negative", "confidence": 0.92, "text": "अपडेट 1: " + wire_text},
                    {"outlet": "wire_2", "label": "negative", "confidence": 0.92, "text": "अपडेट 2: " + wire_text},
                    {"outlet": "wire_3", "label": "negative", "confidence": 0.92, "text": "अपडेट 3: " + wire_text},
                ],
            }
        ]
        maj = run_majority_voting(items)
        sc1, _ = run_sacred_consensus_v1(items)
        sc2, _ = run_sacred_consensus_v2(items)
        self.assertEqual(maj[0].predicted_label, "negative")
        self.assertEqual(sc1[0].predicted_label, "positive")
        self.assertEqual(sc2[0].predicted_label, "positive")


class TestBenchmarkHarness(unittest.TestCase):
    def test_generator_determinism_and_metrics(self):
        s1 = generate_regime_stream("truthful_minority", seed=42, n_events=16, warmup_events=4)
        s2 = generate_regime_stream("truthful_minority", seed=42, n_events=16, warmup_events=4)
        self.assertEqual(len(s1), 16)
        self.assertEqual(s1[5]["observations"], s2[5]["observations"])
        preds, _ = run_sacred_consensus_v2(s1)
        metrics = evaluate_method_on_stream(s1, preds, minority_blocked=False)
        self.assertIn("accuracy", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertIn("cohen_kappa", metrics)
        self.assertIn("ece", metrics)
        self.assertIn("brier_score", metrics)


if __name__ == "__main__":
    unittest.main()
