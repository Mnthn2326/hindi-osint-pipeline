"""Unit tests for the offline ablation & validation benchmark."""

import json
import os
import unittest

from consensus.evaluate_ablation import compute_macro_f1, run_ablation


class TestEvaluateAblation(unittest.TestCase):
    def test_macro_f1_perfect(self):
        self.assertAlmostEqual(
            compute_macro_f1(["positive", "negative", "neutral"], ["positive", "negative", "neutral"]),
            1.0,
            places=4,
        )

    def test_ablation_improves_accuracy_and_quarantines_outlier(self):
        bench_path = os.path.join("consensus", "benchmark_events.json")
        with open(bench_path, "r", encoding="utf-8") as f:
            events = json.load(f)

        report = run_ablation(events)
        self.assertGreaterEqual(report["sacred_accuracy"], report["baseline_accuracy"])
        self.assertGreaterEqual(report["sacred_macro_f1"], report["baseline_macro_f1"])
        self.assertLess(report["sacred_mean_distortion"], report["baseline_mean_distortion"])

        profiles = report["source_profiles"]
        self.assertEqual(profiles["bbc.com"]["status"], "authenticated")
        self.assertEqual(profiles["clickbait-spin.example.com"]["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
