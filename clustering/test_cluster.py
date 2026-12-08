"""Unit tests for incremental centroid assignment in clustering/cluster.py."""

import unittest

import numpy as np

from clustering.cluster import assign_to_existing_centroids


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


if __name__ == "__main__":
    unittest.main()
