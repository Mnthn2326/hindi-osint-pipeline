"""Unit tests for the end-to-end error propagation framework (Conditions A-E)."""

import unittest

from research.experiments.error_propagation import (
    render_markdown_report,
    run_error_propagation,
)


class TestErrorPropagationPipeline(unittest.TestCase):
    def test_oracle_condition_exceeds_full_predicted_deployable(self):
        report = run_error_propagation(generate_visuals=False)
        res = report["condition_results"]
        for k in ("A_oracle_all", "A0_oracle_no_dedup", "B_pred_clusters", "C_pred_entities", "D_pred_impact", "E_full_predicted"):
            self.assertIn(k, res)

        # Deployable Condition E must not exceed Oracle Condition A
        self.assertGreaterEqual(res["A_oracle_all"]["e2e_f1"], res["E_full_predicted"]["e2e_f1"])
        # Predicted entities must exhibit OOV missing FN (unlike Oracle A)
        self.assertGreater(res["C_pred_entities"]["missing_entity_fn"], res["A_oracle_all"]["missing_entity_fn"])
        # Cascading failure traces are extracted cleanly
        self.assertGreater(len(report["cascading_failure_traces"]), 0)
        md = render_markdown_report(report)
        self.assertIn("Oracle Substitution Disclosure", md)
        self.assertIn("E_full_predicted", md)


if __name__ == "__main__":
    unittest.main()
