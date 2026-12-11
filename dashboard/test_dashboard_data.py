"""Unit and headless Streamlit UI tests for the Research Demonstration Dashboard."""

import unittest

from streamlit.testing.v1 import AppTest

from dashboard.data_loader import (
    IMPACT_LABELS,
    build_ablation_comparison_rows,
    build_multiseed_regime_rows,
    build_narrative_consensus_summary,
    build_real_consensus_benchmark_rows,
    build_temporal_analysis_rows,
    extract_case_study_event_intelligence,
    extract_corpus_event_intelligence,
    load_all_research_artifacts,
    load_dataset_metadata,
    load_dictionary_matcher,
    load_real_corpus_data,
    resolve_plot_path,
)
from dashboard.views import build_event_entity_dot


class TestDashboardDataAndTransformers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = load_all_research_artifacts()
        cls.dataset_meta = load_dataset_metadata()
        cls.corpus = load_real_corpus_data()
        cls.dict_tools = load_dictionary_matcher()

    def test_real_artifacts_and_metadata_loaded(self):
        for key in (
            "case_studies",
            "consensus_benchmark",
            "adversarial_eval",
            "ablation_sensitivity",
            "clustering_benchmark",
            "entity_benchmark",
            "impact_benchmark",
            "error_propagation",
            "statistical_validation",
        ):
            self.assertIsNotNone(self.artifacts[key], f"Missing artifact: {key}")
        self.assertIsNotNone(self.dataset_meta["statistics_report"])
        self.assertGreater(len(self.corpus["events"]), 0)
        self.assertGreater(len(self.corpus["articles"]), 0)

    def test_section1_case_study_event_intelligence(self):
        cs0 = self.artifacts["case_studies"]["case_studies"][0]
        intel = extract_case_study_event_intelligence(cs0)
        self.assertEqual(intel["event_id"], cs0["event_id"])
        self.assertEqual(intel["num_articles"], len(cs0["articles"]))
        self.assertGreater(len(intel["entity_nodes"]), 0)
        self.assertGreater(len(intel["evidence_rows"]), 0)
        self.assertIn("REAL-WORLD", intel["provenance"])
        dot = build_event_entity_dot(intel["event_id"], intel["entity_nodes"])
        self.assertIn("digraph G", dot)

    def test_section1_corpus_event_intelligence(self):
        multi_ev = next(e for e in self.corpus["events"] if e.get("article_count", 0) >= 2)
        intel = extract_corpus_event_intelligence(multi_ev, self.corpus["articles"], self.dict_tools)
        self.assertEqual(len(intel["article_rows"]), multi_ev["article_count"])
        self.assertIn("REAL-WORLD COLLECTED CORPUS", intel["provenance"])

    def test_section2_narrative_consensus_distributions_and_outliers(self):
        cs0 = self.artifacts["case_studies"]["case_studies"][0]
        summary = build_narrative_consensus_summary(cs0)
        labels_seen = {r["Label"] for r in summary["distribution_long"]}
        self.assertEqual(labels_seen, set(IMPACT_LABELS))
        self.assertGreater(len(summary["entity_comparison_rows"]), 0)
        self.assertGreater(len(summary["outlet_rows"]), 0)
        self.assertGreater(len(summary["outlier_branch_rows"]), 0)
        self.assertGreater(len(summary["minority_evidence"]), 0)

    def test_section3_temporal_and_trust_evolution(self):
        cs_root = self.artifacts["case_studies"]
        temp = build_temporal_analysis_rows(
            cs_root["case_studies"][0],
            cs_root["global_trust_trajectory"],
        )
        steps = [r["Step"] for r in temp["sci_rows"]]
        self.assertEqual(steps, sorted(steps))
        methods = {r["Method"] for r in temp["score_long"]}
        self.assertEqual(methods, {"Sacred Consensus", "Unweighted Aggregation"})
        self.assertGreater(len(temp["outlet_trust_rows"]), 0)
        self.assertGreater(len(temp["global_trust_long"]), 0)

    def test_section4_benchmarking_rows_preserve_stat_significance(self):
        real_rows = build_real_consensus_benchmark_rows(self.artifacts)
        self.assertGreaterEqual(len(real_rows), 7)
        # Ensure real 24-event non-significance after Holm is surfaced rather than inflated
        ds_row = next(r for r in real_rows if r["Method"] == "dawid_skene")
        self.assertEqual(ds_row["Sig (alpha=0.05)?"], "no")

        syn_rows = build_multiseed_regime_rows(self.artifacts, "syndicated_duplication")
        self.assertTrue(any(r["Sig?"] == "YES" for r in syn_rows))

        abl_rows = build_ablation_comparison_rows(self.artifacts)
        self.assertEqual(len(abl_rows), 9)
        self.assertTrue(any(r["Variant"] == "no_adaptive_trust" and r["Sig?"] == "YES" for r in abl_rows))

    def test_plot_resolution_finds_existing_pngs(self):
        for ref in self.artifacts["adversarial_eval"]["plots"]:
            resolved = resolve_plot_path(ref)
            self.assertIsNotNone(resolved, f"Plot not found: {ref}")
            self.assertTrue(resolved.exists())


class TestDashboardStreamlitAppTest(unittest.TestCase):
    def test_headless_app_renders_four_sections_without_exceptions(self):
        at = AppTest.from_file("dashboard/app.py")
        at.run(timeout=30)
        self.assertFalse(at.exception, f"Streamlit raised exception: {at.exception}")
        header_values = [h.value for h in at.header]
        self.assertIn("SECTION 1: EVENT INTELLIGENCE", header_values)
        self.assertIn("SECTION 2: NARRATIVE CONSENSUS", header_values)
        self.assertIn("SECTION 3: TEMPORAL ANALYSIS", header_values)
        self.assertIn("SECTION 4: RESEARCH BENCHMARKING", header_values)

    def test_headless_app_switches_to_full_corpus_mode(self):
        at = AppTest.from_file("dashboard/app.py")
        at.run(timeout=30)
        at.sidebar.radio[0].set_value("Collected Hindi News Corpus (Full Dataset)").run(timeout=30)
        self.assertFalse(at.exception, f"Corpus mode raised exception: {at.exception}")


if __name__ == "__main__":
    unittest.main()
