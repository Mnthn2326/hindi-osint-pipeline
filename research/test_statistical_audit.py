"""Unit tests for the statistical validity audit primitives and runner."""

import unittest

from research.experiments.statistical_audit import (
    clustered_paired_bootstrap,
    exact_mcnemar_test,
    holm_bonferroni,
    paired_seed_statistics,
)


class TestStatisticalAuditPrimitives(unittest.TestCase):
    def test_exact_mcnemar_known_discordant_counts(self):
        y_true = [1] * 10
        pred_a = [1] * 9 + [0]  # 9 right
        pred_b = [1] * 2 + [0] * 8  # 2 right; b=7, c=0 -> 2 * 0.5^7 = 1/64 = 0.015625
        res = exact_mcnemar_test(y_true, pred_a, pred_b)
        self.assertEqual(res["a_only_correct_b"], 7)
        self.assertEqual(res["b_only_correct_c"], 0)
        self.assertAlmostEqual(res["exact_p_value"], 2.0 * (0.5 ** 7), places=5)
        self.assertAlmostEqual(res["cohen_g"], 0.5, places=4)

    def test_holm_bonferroni_step_down(self):
        out = holm_bonferroni([0.005, 0.03, 0.04], alpha=0.05)
        # Ranks sorted: 0.005 * 3 = 0.015 (sig), 0.03 * 2 = 0.06 (ns), 0.04 * 1 = 0.06 (ns monotonic)
        self.assertTrue(out[0]["significant_0_05"])
        self.assertFalse(out[1]["significant_0_05"])
        self.assertFalse(out[2]["significant_0_05"])
        self.assertAlmostEqual(out[0]["holm_adjusted_p"], 0.015)
        self.assertAlmostEqual(out[1]["holm_adjusted_p"], 0.06)
        self.assertAlmostEqual(out[2]["holm_adjusted_p"], 0.06)

    def test_clustered_bootstrap_uses_unique_clusters(self):
        # 4 clusters, multiple items inside each cluster
        clusters = ["ev1", "ev1", "ev1", "ev2", "ev2", "ev3", "ev4"]
        scores_a = [1, 1, 1, 1, 1, 1, 0]
        scores_b = [0, 0, 0, 0, 0, 1, 0]
        res = clustered_paired_bootstrap(
            clusters,
            lambda idxs: (
                sum(scores_a[i] for i in idxs) / len(idxs),
                sum(scores_b[i] for i in idxs) / len(idxs),
            ),
            n_boot=200,
        )
        self.assertEqual(res["num_independent_clusters"], 4)
        self.assertEqual(res["num_raw_items"], 7)
        self.assertGreater(res["obs_delta"], 0.0)

    def test_paired_seed_statistics(self):
        a = [0.90, 0.92, 0.89, 0.91, 0.93, 0.90]
        b = [0.40, 0.41, 0.39, 0.42, 0.40, 0.38]
        st = paired_seed_statistics(a, b, n_boot=300)
        self.assertGreater(st["cohen_d"], 5.0)
        self.assertLess(st["wilcoxon_p"], 0.05)

    def test_paired_seed_statistics_constant_delta_avoids_zero_std_blowup(self):
        a = [0.9818, 0.9636, 0.9818, 0.9636, 0.9818]
        b = [0.9091, 0.8909, 0.9091, 0.8909, 0.9091]
        st = paired_seed_statistics(a, b, n_boot=200)
        self.assertIsNone(st["cohen_d"])
        self.assertLess(st["paired_t_p"], 0.01)


if __name__ == "__main__":
    unittest.main()
