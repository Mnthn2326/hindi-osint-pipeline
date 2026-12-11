"""Unit tests for incremental centroid assignment and temporal constraints in clustering/cluster.py."""

import unittest
from datetime import datetime, timedelta

import numpy as np

from clustering.cluster import (
    assign_to_existing_centroids,
    get_temporal_window_hours,
    infer_event_temporal_category,
)
from research.experiments.evaluate_clustering_windows import evaluate_temporal_windows


class TestIncrementalCluster(unittest.TestCase):
    def test_assign_to_existing_centroids(self):
        centroids = {
            10: np.array([1.0, 0.0, 0.0]),
            20: np.array([0.0, 1.0, 0.0]),
        }
        post_ids = np.array([101, 102, 103])
        embeddings = np.array(
            [
                [0.98, 0.1, 0.0],   # close to event 10
                [0.05, 0.99, 0.0],  # close to event 20
                [0.0, 0.0, 1.0],    # orthogonal -> unassigned
            ]
        )

        assigned, leftover = assign_to_existing_centroids(
            post_ids, embeddings, centroids, threshold=0.80
        )
        self.assertEqual(len(assigned), 2)
        self.assertEqual(assigned[0][0], 10)
        self.assertEqual(assigned[0][1], 101)
        self.assertEqual(assigned[1][0], 20)
        self.assertEqual(assigned[1][1], 102)
        self.assertEqual(leftover, [2])

    def test_temporal_window_blocks_stale_recurring_merge(self):
        t0 = datetime(2026, 10, 1, 9, 0, 0)
        centroids = {1: np.array([1.0, 0.0, 0.0])}
        event_ts = {1: t0}
        post_ids = np.array([201, 202])
        embeddings = np.array([[0.99, 0.05, 0.0], [0.99, 0.05, 0.0]])
        post_ts = {
            201: t0 + timedelta(hours=24),   # within 72h window -> attach
            202: t0 + timedelta(hours=120),  # 5 days > 72h -> separate new event
        }

        assigned, leftover = assign_to_existing_centroids(
            post_ids,
            embeddings,
            centroids,
            threshold=0.78,
            post_timestamps=post_ts,
            event_timestamps=event_ts,
            default_window_hours=72.0,
        )
        self.assertEqual([(eid, pid) for eid, pid, _ in assigned], [(1, 201)])
        self.assertEqual(leftover, [1])

    def test_adaptive_category_windows_and_evaluation(self):
        self.assertEqual(infer_event_temporal_category("निफ्टी 50 में गिरावट"), "flash_market_weather")
        self.assertEqual(infer_event_temporal_category("आरबीआई ने रेपो रेट स्थिर रखा"), "policy_macro_earnings")
        self.assertEqual(infer_event_temporal_category("सुप्रीम कोर्ट में सुनवाई"), "ongoing_geopolitical_legal")
        self.assertLess(
            get_temporal_window_hours("निफ्टी में उछाल"),
            get_temporal_window_hours("सुप्रीम कोर्ट में जांच"),
        )

        report = evaluate_temporal_windows()
        self.assertEqual(report["adaptive"]["false_merges"], 0)
        self.assertEqual(report["adaptive"]["false_splits"], 0)
        self.assertGreater(report["adaptive"]["ari"], report["unbounded"]["ari"])


if __name__ == "__main__":
    unittest.main()
