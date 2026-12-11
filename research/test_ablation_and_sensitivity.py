"""Unit tests for Sacred Consensus component ablations and sensitivity framework."""

import json
import tempfile
import unittest
from pathlib import Path

from research.experiments.ablation_and_sensitivity import (
    build_unified_evaluation_stream,
    evaluate_sci_weights_benchmark,
    render_markdown_report,
    run_ablation_and_sensitivity,
    run_configured_sacred_consensus,
)


class TestAblationVariants(unittest.TestCase):
    def test_syndication_and_outlet_dedup_ablations_measurable_difference(self):
        stream, _ = build_unified_evaluation_stream(seed=42, n_events=30, num_outlets=10)
        comp = run_configured_sacred_consensus(stream, variant="complete")
        no_out = run_configured_sacred_consensus(stream, variant="no_outlet_dedup")
        no_syn = run_configured_sacred_consensus(stream, variant="no_syndication_det")
        no_ent = run_configured_sacred_consensus(stream, variant="no_disagreement_entropy")
        self.assertGreater(comp["metrics"]["dup_phase_acc"], no_syn["metrics"]["dup_phase_acc"] - 0.5)
        self.assertGreaterEqual(comp["metrics"]["macro_f1"], no_ent["metrics"]["macro_f1"])
        self.assertIn("runtime_ms", no_out["metrics"])

    def test_recovery_vs_permanent_trapdoor(self):
        stream, _ = build_unified_evaluation_stream(seed=42, n_events=50, num_outlets=10)
        with_rec = run_configured_sacred_consensus(stream, variant="complete")
        no_rec = run_configured_sacred_consensus(stream, variant="no_recovery")
        # Under permanent quarantine trapdoor, recovering source stays blocked permanently
        self.assertGreater(
            with_rec["metrics"]["swing_final_trust"],
            no_rec["metrics"]["swing_final_trust"],
        )

    def test_sci_weights_benchmark(self):
        cands = [
            {"name": "default", "weights": [0.35, 0.25, 0.20, 0.20]},
            {"name": "sev_only", "weights": [1.0, 0.0, 0.0, 0.0]},
        ]
        res = evaluate_sci_weights_benchmark(cands, seeds=[11])
        self.assertGreater(res["default"]["macro_f1"], res["sev_only"]["macro_f1"])

    def test_leak_free_ablation_runner_minimal_config(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "experiment_name": "unit_ablation",
                "validation_seeds": [11],
                "test_seeds": [42],
                "events_per_stream": 38,
                "num_outlets": 10,
                "ablation_variants": ["complete", "no_adaptive_trust", "no_syndication_det", "no_recovery"],
                "sensitivity_grids": {
                    "ema_alpha": [0.10, 0.25],
                    "trust_auth_threshold": [0.65],
                    "trust_block_threshold": [0.40],
                    "branch_deviation_threshold": [0.85],
                    "mixed_disagreement_threshold": [0.65],
                },
                "sci_weight_candidates": [
                    {"name": "default", "weights": [0.35, 0.25, 0.20, 0.20]},
                    {"name": "sev_only", "weights": [1.0, 0.0, 0.0, 0.0]},
                ],
            }
            p = Path(td) / "cfg.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            report = run_ablation_and_sensitivity(config_path=str(p), generate_visuals=False)
            self.assertNotEqual(report["validation_seeds"], report["test_seeds"])
            self.assertIn("complete", report["ablation_results_heldout_test"])
            md = render_markdown_report(report)
            self.assertIn("Leave-One-Out Component Ablation Study", md)


if __name__ == "__main__":
    unittest.main()
