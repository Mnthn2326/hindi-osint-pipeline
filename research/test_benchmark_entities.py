"""Unit tests for the Hindi entity extraction and resolution benchmark framework."""

import json
import tempfile
import unittest
from pathlib import Path

from research.experiments.benchmark_entities import (
    evaluate_predictions,
    load_dictionary_index,
    predict_for_document,
    render_markdown_report,
    run_benchmark,
)
from entities.extract import compile_alias_matcher


class TestEntityBenchmarkCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.alias_map, cls.id_to_name, cls.id_to_type = load_dictionary_index()
        cls.matcher = compile_alias_matcher(cls.alias_map)

    def test_ambiguous_guard_blocks_non_market_gold_and_electricity_bill(self):
        theft_text = "मुंबई के दादर में 650 ग्राम सोना चोरी हो गया।"
        bill_text = "पीएम योजना से घरों का बिजली बिल जीरो हो गया।"

        unguarded_theft = {p["canonical_name"] for p in predict_for_document(
            theft_text, "dict_unguarded", self.alias_map, self.id_to_name, self.id_to_type, self.matcher
        )}
        guarded_theft = {p["canonical_name"] for p in predict_for_document(
            theft_text, "dict_only", self.alias_map, self.id_to_name, self.id_to_type, self.matcher
        )}
        self.assertIn("Gold", unguarded_theft)
        self.assertNotIn("Gold", guarded_theft)

        unguarded_bill = {p["canonical_name"] for p in predict_for_document(
            bill_text, "dict_unguarded", self.alias_map, self.id_to_name, self.id_to_type, self.matcher
        )}
        guarded_bill = {p["canonical_name"] for p in predict_for_document(
            bill_text, "dict_only", self.alias_map, self.id_to_name, self.id_to_type, self.matcher
        )}
        self.assertIn("Power Sector", unguarded_bill)
        self.assertNotIn("Power Sector", guarded_bill)

    def test_oov_and_hybrid_evaluation_metrics(self):
        records = [
            {
                "short_id": "ex1",
                "cleaned_text": "स्टारलिंक भारत में सर्विस देगा, एलन मस्क ने कहा।",
                "doc_slices": ["hindi_transliteration", "oov_unseen"],
                "gold_mentions": [
                    {"surface": "स्टारलिंक", "entity_type": "ORG", "canonical_name": "Starlink", "in_dict": False, "slices": ["oov_unseen"]},
                    {"surface": "भारत", "entity_type": "LOC", "canonical_name": "India", "in_dict": True, "slices": []},
                    {"surface": "एलन मस्क", "entity_type": "PER", "canonical_name": "Elon Musk", "in_dict": False, "slices": ["oov_unseen"]},
                ],
            }
        ]
        # Hybrid gets OOV spans + dict
        spans = [
            {"word": "स्टारलिंक", "entity_group": "ORG"},
            {"word": "एलन मस्क", "entity_group": "PER"},
        ]
        pred_hyb = [
            predict_for_document(
                records[0]["cleaned_text"], "hybrid", self.alias_map, self.id_to_name, self.id_to_type, self.matcher, ner_spans=spans
            )
        ]
        ev = evaluate_predictions(records, pred_hyb, ["oov_unseen", "hindi_transliteration"])
        self.assertAlmostEqual(ev["micro"]["precision"], 1.0)
        self.assertAlmostEqual(ev["micro"]["recall"], 1.0)
        self.assertAlmostEqual(ev["entity_resolution_accuracy"], 1.0)
        self.assertAlmostEqual(ev["oov_coverage"], 1.0)


class TestEntityBenchmarkRunner(unittest.TestCase):
    def test_real_gold_runs_and_mocked_live_models_compare(self):
        def fake_loader(model_name: str, agg: str):
            def _pipe(text: str):
                out = []
                if "एलन मस्क" in text:
                    out.append({"word": "एलन मस्क", "entity_group": "PER"})
                if "IndicNER" in model_name and "स्टारलिंक" in text:
                    out.append({"word": "स्टारलिंक", "entity_group": "ORG"})
                if "RBI" in text:
                    out.append({"word": "RBI", "entity_group": "ORG"})
                return out

            return _pipe

        report = run_benchmark(with_live_ner=True, generate_visuals=False, ner_loader=fake_loader)
        self.assertEqual(report["dataset"]["num_articles"], 28)
        self.assertEqual(report["skipped_models"], {})
        for expected_key in ("dict_unguarded", "dict_only", "indicner_only", "hybrid_indicner", "hindi_roberta_ner_only", "hybrid_hindi_roberta_ner"):
            self.assertIn(expected_key, report["live_results"])
        self.assertGreater(
            report["live_results"]["hybrid_indicner"]["oov_coverage"],
            report["live_results"]["hybrid_hindi_roberta_ner"]["oov_coverage"],
        )
        md = render_markdown_report(report)
        self.assertIn("indicner_only", md)
        self.assertIn("hindi_roberta_ner_only", md)

    def test_live_ner_import_error_recorded_not_silenced(self):
        def broken_loader(model_name: str, agg: str):
            raise ImportError("huggingface-hub<1.0 required")

        report = run_benchmark(with_live_ner=True, generate_visuals=False, ner_loader=broken_loader)
        self.assertIn("indicner", report["skipped_models"])
        self.assertIn("hindi_roberta_ner", report["skipped_models"])
        self.assertEqual(report["live_results"]["dict_only"]["oov_total"], 58)


if __name__ == "__main__":
    unittest.main()
