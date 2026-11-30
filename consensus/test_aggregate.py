"""Unit tests for consensus aggregation logic."""

import math
import unittest

from consensus.aggregate import (
    classify_source_status,
    compute_branch_deviation,
    compute_consensus,
    compute_disagreement,
    compute_narrative_drift,
    compute_sacred_consensus,
    compute_situation_criticality,
    is_outlier_branch,
    signed_impact,
    update_source_trust,
)


class TestConsensus(unittest.TestCase):
    
    def test_all_agree(self):
        """Test that full agreement yields 0.0 disagreement."""
        labels = ["positive", "positive", "positive"]
        confs = [0.9, 0.8, 0.95]
        
        self.assertEqual(compute_consensus(labels, confs), "positive")
        self.assertAlmostEqual(compute_disagreement(labels), 0.0, places=4)
        
    def test_fifty_fifty_split(self):
        """Test a 50/50 split and tie-breaking by confidence."""
        labels = ["positive", "positive", "negative", "negative"]
        # average pos conf = (0.9 + 0.7) / 2 = 0.8
        # average neg conf = (0.6 + 0.6) / 2 = 0.6
        # Tie break should pick positive
        confs = [0.9, 0.7, 0.6, 0.6]
        
        self.assertEqual(compute_consensus(labels, confs), "positive")
        
        score = compute_disagreement(labels)
        # 50/50 split with 3 max classes: H = 1.0, max_H = 1.58496
        # normalized = 1.0 / 1.58496 = 0.6309
        expected = 1.0 / math.log2(3)
        self.assertAlmostEqual(score, expected, places=4)
        
    def test_three_way_split(self):
        """Test a perfect 3-way split yields max disagreement (1.0)."""
        labels = ["positive", "negative", "neutral"]
        confs = [0.5, 0.5, 0.9]
        
        # Tie break should pick neutral (0.9 avg conf)
        self.assertEqual(compute_consensus(labels, confs), "neutral")
        
        score = compute_disagreement(labels)
        # H = 1.58496, max_H = 1.58496 -> normalized = 1.0
        self.assertAlmostEqual(score, 1.0, places=4)
        
    def test_empty_and_single(self):
        self.assertEqual(compute_disagreement([]), 0.0)
        self.assertEqual(compute_disagreement(["positive"]), 0.0)

    def test_sacred_consensus_excludes_blocked_source(self):
        """A blocked source (weight=0.0) must not flip the Sacred Timeline."""
        labels = ["positive", "positive", "negative"]
        confs = [0.85, 0.90, 0.99]
        weights = [0.8, 0.8, 0.0]  # 3rd source is blocked

        lbl, sacred_score, disagreement = compute_sacred_consensus(labels, confs, weights=weights)
        self.assertEqual(lbl, "positive")
        self.assertGreater(sacred_score, 0.8)
        self.assertEqual(disagreement, 0.0)

    def test_sacred_consensus_mixed_threshold(self):
        """High disagreement across 3 classes triggers 'mixed' consensus label."""
        labels = ["positive", "negative", "neutral"]
        confs = [0.9, 0.9, 0.8]
        lbl, _, disagreement = compute_sacred_consensus(labels, confs)
        self.assertEqual(lbl, "mixed")
        self.assertAlmostEqual(disagreement, 1.0, places=4)

    def test_branch_deviation_and_outlier(self):
        dev = compute_branch_deviation(signed_impact("negative", 0.9), 0.8)
        self.assertAlmostEqual(dev, 1.7, places=4)
        self.assertTrue(is_outlier_branch(dev, num_outlets=3))
        self.assertFalse(is_outlier_branch(dev, num_outlets=1))

    def test_source_trust_ema_progression(self):
        """Aligned sources rise to authenticated; persistent outliers drop to blocked."""
        good_trust = 0.50
        bad_trust = 0.50
        for _ in range(10):
            good_trust = update_source_trust(good_trust, deviation=0.1)
            bad_trust = update_source_trust(bad_trust, deviation=1.8)

        self.assertEqual(classify_source_status(good_trust), "authenticated")
        self.assertEqual(classify_source_status(bad_trust), "blocked")

    def test_narrative_drift_and_criticality(self):
        self.assertAlmostEqual(compute_narrative_drift([0.2, -0.5]), -0.7, places=4)
        self.assertEqual(compute_narrative_drift([0.2]), 0.0)

        esc_score, esc_status = compute_situation_criticality(
            neg_severity=0.9, drift_velocity=-0.7, spillover_ratio=0.8, disagreement=0.7
        )
        self.assertEqual(esc_status, "ESCALATING")
        self.assertGreaterEqual(esc_score, 0.65)

        imp_score, imp_status = compute_situation_criticality(
            neg_severity=0.1, drift_velocity=0.4, spillover_ratio=0.0, disagreement=0.1
        )
        self.assertEqual(imp_status, "IMPROVING")
        self.assertLess(imp_score, 0.65)

if __name__ == "__main__":
    unittest.main()
