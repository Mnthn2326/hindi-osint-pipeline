"""Unit tests for the Hindi news event clustering benchmark framework."""

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research.experiments.benchmark_clustering import (
    analyze_event_sizes,
    analyze_recurring_pairs,
    compute_bcubed_metrics,
    compute_cluster_purity,
    compute_pairwise_errors,
    evaluate_clustering,
    render_markdown_report,
    run_agglomerative,
    run_benchmark,
    run_incremental_clustering,
)


class TestClusteringMetrics(unittest.TestCase):
    def test_perfect_bcubed_and_purity(self):
        y_true = ["e1", "e1", "e2", "e2", "e3"]
        y_pred = [10, 10, 20, 20, 30]
        p, r, f1 = compute_bcubed_metrics(y_true, y_pred)
        self.assertAlmostEqual(p, 1.0)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(f1, 1.0)
        self.assertAlmostEqual(compute_cluster_purity(y_true, y_pred), 1.0)

    def test_bcubed_known_mixed_case(self):
        # Pred cluster 0 has [e1, e1, e2]; pred cluster 1 has [e2]
        y_true = ["e1", "e1", "e2", "e2"]
        y_pred = [0, 0, 0, 1]
        p, r, f1 = compute_bcubed_metrics(y_true, y_pred)
        # Item 0,1: P=2/3, R=1.0; Item 2: P=1/3, R=1/2; Item 3: P=1.0, R=1/2
        expected_p = (2 / 3 + 2 / 3 + 1 / 3 + 1.0) / 4
        expected_r = (1.0 + 1.0 + 0.5 + 0.5) / 4
        expected_f1 = 2 * expected_p * expected_r / (expected_p + expected_r)
        self.assertAlmostEqual(p, expected_p, places=5)
        self.assertAlmostEqual(r, expected_r, places=5)
        self.assertAlmostEqual(f1, expected_f1, places=5)
        # Purity: cluster 0 majority=2 (e1), cluster 1 majority=1 (e2) => 3/4 = 0.75
        self.assertAlmostEqual(compute_cluster_purity(y_true, y_pred), 0.75)

    def test_pairwise_false_merges_and_splits(self):
        y_true = ["e1", "e1", "e2", "e2"]
        y_pred = [0, 1, 0, 0]
        # Same GT: (0,1) split -> false_splits=1; (2,3) same -> ok
        # Diff GT merged: (0,2), (0,3) -> false_merges=2; (1,2),(1,3) -> diff
        err = compute_pairwise_errors(y_true, y_pred)
        self.assertEqual(err["false_splits"], 1)
        self.assertEqual(err["false_merges"], 2)
        metrics = evaluate_clustering(y_true, y_pred)
        self.assertIn("ari", metrics)
        self.assertIn("nmi", metrics)
        self.assertIn("bcubed_f1", metrics)
        self.assertIn("purity", metrics)


class TestTemporalConstraints(unittest.TestCase):
    def test_incremental_temporal_separation(self):
        emb = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)
        texts = ["चुनाव आयोग की घोषणा", "चुनाव आयोग की घोषणा"]
        t0 = datetime(2025, 11, 1, 10, 0, 0)
        ts = [t0, t0 + timedelta(days=10)]

        pred_unbounded = run_incremental_clustering(emb, texts, ts, sim_threshold=0.75, temporal_mode="unbounded")
        pred_72h = run_incremental_clustering(emb, texts, ts, sim_threshold=0.75, temporal_mode="fixed_72h")

        self.assertEqual(pred_unbounded[0], pred_unbounded[1])
        self.assertNotEqual(pred_72h[0], pred_72h[1])

    def test_agglomerative_temporal_separation(self):
        emb = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)
        texts = ["सुप्रीम कोर्ट में सुनवाई", "सुप्रीम कोर्ट में सुनवाई"]
        t0 = datetime(2025, 10, 15, 10, 0, 0)
        ts = [t0, t0 + timedelta(days=12)]

        pred_unbounded = run_agglomerative(emb, texts, ts, distance_threshold=0.4, temporal_mode="unbounded")
        pred_72h = run_agglomerative(emb, texts, ts, distance_threshold=0.4, temporal_mode="fixed_72h")

        self.assertEqual(pred_unbounded[0], pred_unbounded[1])
        self.assertNotEqual(pred_72h[0], pred_72h[1])


class TestBenchmarkEndToEnd(unittest.TestCase):
    def _write_synthetic_fixture(self, tmp: Path) -> Path:
        t0 = datetime(2025, 11, 1, 9, 0, 0)
        records = [
            # Dev events (2 distinct events, 6 items total so UMAP neighbors/min_cluster_size safe)
            {"gold_event_id": "dev_a", "gold_event_size": 3, "outlet": "AajTak", "published_at": t0.isoformat(), "cleaned_text": "निपाह वायरस केरल जांच शुरू"},
            {"gold_event_id": "dev_a", "gold_event_size": 3, "outlet": "NDTV", "published_at": (t0 + timedelta(hours=2)).isoformat(), "cleaned_text": "निपाह वायरस केरल अलर्ट जारी"},
            {"gold_event_id": "dev_a", "gold_event_size": 3, "outlet": "AmarUjala", "published_at": (t0 + timedelta(hours=4)).isoformat(), "cleaned_text": "केरल में निपाह वायरस स्वास्थ्य विभाग"},
            {"gold_event_id": "dev_b", "gold_event_size": 3, "outlet": "AajTak", "published_at": (t0 + timedelta(days=1)).isoformat(), "cleaned_text": "वंदे भारत ट्रेन दिल्ली जयपुर शुरुआत"},
            {"gold_event_id": "dev_b", "gold_event_size": 3, "outlet": "NDTV", "published_at": (t0 + timedelta(days=1, hours=3)).isoformat(), "cleaned_text": "दिल्ली जयपुर वंदे भारत एक्सप्रेस ट्रेन"},
            {"gold_event_id": "dev_b", "gold_event_size": 3, "outlet": "Dainik", "published_at": (t0 + timedelta(days=1, hours=5)).isoformat(), "cleaned_text": "वंदे भारत ट्रेन किराया समय सारिणी"},
            # Test events (including recurring pair ev_delimitation_nov vs ev_maharashtra_delim_dec)
            {"gold_event_id": "ev_delimitation_nov", "gold_event_size": 2, "outlet": "AajTak", "published_at": t0.isoformat(), "cleaned_text": "परिसीमन आयोग बैठक दक्षिण भारत सीट विवाद"},
            {"gold_event_id": "ev_delimitation_nov", "gold_event_size": 2, "outlet": "NDTV", "published_at": (t0 + timedelta(hours=3)).isoformat(), "cleaned_text": "परिसीमन आयोग रिपोर्ट बैठक विवाद"},
            {"gold_event_id": "ev_maharashtra_delim_dec", "gold_event_size": 2, "outlet": "AajTak", "published_at": (t0 + timedelta(days=25)).isoformat(), "cleaned_text": "महाराष्ट्र परिसीमन वार्ड सीमा चुनाव आयोग"},
            {"gold_event_id": "ev_maharashtra_delim_dec", "gold_event_size": 2, "outlet": "NDTV", "published_at": (t0 + timedelta(days=25, hours=2)).isoformat(), "cleaned_text": "महाराष्ट्र वार्ड परिसीमन अधिसूचना जारी"},
            {"gold_event_id": "test_single", "gold_event_size": 1, "outlet": "Jagran", "published_at": (t0 + timedelta(days=3)).isoformat(), "cleaned_text": "अंतरिक्ष यान इसरो प्रक्षेपण श्रीहरिकोटा"},
            {"gold_event_id": "test_c", "gold_event_size": 3, "outlet": "AajTak", "published_at": (t0 + timedelta(days=5)).isoformat(), "cleaned_text": "मानसून बारिश मुंबई जलभराव चेतावनी"},
            {"gold_event_id": "test_c", "gold_event_size": 3, "outlet": "NDTV", "published_at": (t0 + timedelta(days=5, hours=2)).isoformat(), "cleaned_text": "मुंबई भारी बारिश रेड अलर्ट मौसम"},
            {"gold_event_id": "test_c", "gold_event_size": 3, "outlet": "Zee", "published_at": (t0 + timedelta(days=5, hours=4)).isoformat(), "cleaned_text": "मुंबई बारिश लोकल ट्रेन प्रभावित"},
        ]
        gold_path = tmp / "gold.jsonl"
        with open(gold_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        cfg = {
            "experiment_name": "unit_test_bench",
            "seed": 42,
            "gold_dataset_path": str(gold_path),
            "split": {"dev_event_ids": ["dev_a", "dev_b"]},
            "encoders": {
                "tfidf": {"analyzer": "char_wb", "ngram_range": [3, 4], "sublinear_tf": True, "max_features": 2000},
                "hindi_sbert": {"model_name": "mock/hindi-sbert"},
                "multilingual_sbert": {"model_name": "mock/multi-sbert"},
            },
            "algorithms": {
                "existing_umap_hdbscan": {"umap_n_neighbors": 3, "umap_n_components": 2, "hdbscan_min_cluster_size": 2},
                "agglomerative": {"linkage": "average", "dev_distance_threshold_grid": [0.4, 0.7]},
                "incremental": {
                    "dev_sim_threshold_grid": [0.3, 0.5],
                    "temporal_modes": ["unbounded", "fixed_72h", "fixed_168h", "adaptive"],
                },
            },
        }
        cfg_path = tmp / "cfg.json"
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        return cfg_path

    def test_benchmark_tfidf_and_mocked_sbert_no_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = self._write_synthetic_fixture(Path(td))

            class FakeSentenceTransformer:
                def __init__(self, name):
                    self.name = name

                def encode(self, texts, batch_size=32, show_progress_bar=False):
                    rng = np.random.default_rng(7 if "hindi" in self.name else 11)
                    return rng.normal(size=(len(texts), 8))

            fake_mod = SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
            with patch.dict(sys.modules, {"sentence_transformers": fake_mod}):
                report = run_benchmark(config_path=str(cfg_path), with_sbert=True, generate_visuals=False)

            self.assertEqual(report["dataset"]["dev_events"], 2)
            self.assertEqual(report["dataset"]["test_events"], 4)
            self.assertEqual(report["skipped_encoders"], {})
            self.assertIn("tfidf__umap_hdbscan", report["test_results"])
            self.assertIn("hindi_sbert__incremental_adaptive", report["test_results"])
            self.assertIn("multilingual_sbert__agglomerative_adaptive", report["test_results"])
            self.assertIn("fixed_72h", report["temporal_ablation_full_gold"])
            md = render_markdown_report(report)
            self.assertIn("Comparative Results", md)

    def test_skipped_sbert_graceful_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = self._write_synthetic_fixture(Path(td))
            with patch.dict(sys.modules, {"sentence_transformers": None}):
                report = run_benchmark(config_path=str(cfg_path), with_sbert=True, generate_visuals=False)
            self.assertIn("hindi_sbert", report["skipped_encoders"])
            self.assertIn("multilingual_sbert", report["skipped_encoders"])
            self.assertIn("tfidf__incremental_adaptive", report["test_results"])

    def test_analyze_event_sizes_and_recurring_pairs(self):
        recs = [
            {"gold_event_id": "ev_delimitation_nov", "gold_event_size": 1},
            {"gold_event_id": "ev_maharashtra_delim_dec", "gold_event_size": 1},
        ]
        sizes = analyze_event_sizes(recs, ["ev_delimitation_nov", "ev_maharashtra_delim_dec"], [0, 1])
        self.assertIn("singleton (1)", sizes)
        self.assertAlmostEqual(sizes["singleton (1)"]["bcubed_f1"], 1.0)
        rec_chk = analyze_recurring_pairs(recs, [0, 0])
        self.assertEqual(rec_chk["evaluated_recurring_pairs"], 1)
        self.assertEqual(rec_chk["false_recurring_merges"], 1)


if __name__ == "__main__":
    unittest.main()
