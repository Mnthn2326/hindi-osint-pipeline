"""Unit tests for the real-world Hindi OSINT case study framework."""

import unittest

from research.experiments.case_studies import (
    render_markdown_report,
    run_case_studies,
)


class TestCaseStudiesFramework(unittest.TestCase):
    def test_three_real_case_studies_end_to_end_without_visuals(self):
        report = run_case_studies(generate_visuals=False)
        self.assertEqual(report["num_case_studies"], 3)
        self.assertEqual(report["total_real_articles"], 24)
        self.assertIn("ev_modi_tour", [s["event_id"] for s in report["case_studies"]])
        self.assertIn("ev_fed_market", [s["event_id"] for s in report["case_studies"]])
        self.assertIn("ev_bhullar", [s["event_id"] for s in report["case_studies"]])

        for st in report["case_studies"]:
            self.assertGreater(len(st["timeline"]), 0)
            self.assertGreater(len(st["missing_sources"]), 0)
            self.assertTrue(st["collection_limitations"])
            # Minority/contradictory evidence preserved on conflicting events
            self.assertGreater(len(st["minority_and_contradictory_evidence"]), 0)
            # Outlet-collapsed Sacred Consensus count <= raw article count
            for cv in st["comparison_by_entity"].values():
                self.assertLessEqual(cv["collapsed_outlet_count"], cv["raw_article_count"])

        md = render_markdown_report(report)
        self.assertIn("Methodological Caution", md)
        self.assertIn("Missing Sources & Collection Limitations", md)


if __name__ == "__main__":
    unittest.main()
