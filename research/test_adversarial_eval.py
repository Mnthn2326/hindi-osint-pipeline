"""Unit tests for controlled synthetic adversarial evaluation framework."""

import json
import tempfile
import unittest
from pathlib import Path

from research.experiments.adversarial_eval import (
    generate_controlled_scenario,
    render_markdown_report,
    run_evaluation,
    trace_recovery_trajectories,
)


class TestControlledScenarios(unittest.TestCase):
    def test_all_required_scenarios_deterministic_and_parameterized(self):
        scenarios = [
            "normal_reporting",
            "adversarial_10pct",
            "adversarial_20pct",
            "adversarial_30pct",
            "adversarial_40pct",
            "syndicated_content",
            "coordinated_behavior",
            "minority_truthful",
            "cold_start_sources",
            "sudden_corruption",
            "recovery_penalized_sources",
            "inconsistent_historical_reliability",
            "missing_incomplete_reporting",
        ]
        for sc in scenarios:
            s1 = generate_controlled_scenario(sc, seed=42, num_outlets=10, num_events=24, warmup_events=6)
            s2 = generate_controlled_scenario(sc, seed=42, num_outlets=10, num_events=24, warmup_events=6)
            self.assertEqual(len(s1), 24)
            self.assertEqual(s1[12]["observations"], s2[12]["observations"])

    def test_adversarial_ratio_control_variable(self):
        s_40 = generate_controlled_scenario("adversarial_40pct", seed=7, num_outlets=10, num_events=5)
        adv_outlets = {o["outlet"] for o in s_40[0]["observations"] if o["outlet"].startswith("adv_")}
        self.assertEqual(len(adv_outlets), 4)

    def test_recovery_trajectory_tracks_drop_and_recovery(self):
        traj = trace_recovery_trajectories(seed=42, num_events=36)
        self.assertEqual(len(traj["sc_v1_trust"]), 36)
        self.assertEqual(len(traj["sc_v2_trust"]), 36)
        # Trust during corruption end (t=19) is lower than before corruption (t=9)
        self.assertLess(traj["sc_v1_trust"][19], traj["sc_v1_trust"][9])
        self.assertLess(traj["sc_v2_trust"][19], traj["sc_v2_trust"][9])
        # Recovery (t=35) raises trust above t=19 trough
        self.assertGreater(traj["sc_v1_trust"][-1], traj["sc_v1_trust"][19])
        self.assertGreater(traj["sc_v2_trust"][-1], traj["sc_v2_trust"][19])

    def test_evaluation_pipeline_on_minimal_config(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "experiment_name": "unit_adv_test",
                "synthetic_only_disclaimer": "Synthetic only.",
                "seeds": [42],
                "defaults": {"num_outlets": 6, "num_events": 24, "warmup_events": 6, "base_reliability": 0.90},
                "scenarios": ["normal_reporting", "adversarial_40pct", "syndicated_content", "coordinated_behavior", "minority_truthful"],
                "sweeps": {
                    "adversarial_ratio": [0.0, 0.3],
                    "duplication_ratio": [0.0, 0.5],
                    "source_correlation": [0.0, 0.8],
                    "missing_prob": [0.0, 0.4],
                },
                "methods": ["majority_voting", "dawid_skene", "sacred_consensus_v1", "sacred_consensus_v2"],
            }
            p = Path(td) / "cfg.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            report = run_evaluation(config_path=str(p), generate_visuals=False)
            self.assertIn("adversarial_40pct", report["scenario_results"])
            self.assertIn("source_correlation", report["sweep_results"])
            md = render_markdown_report(report)
            self.assertIn("Controlled Synthetic Adversarial Evaluation Report", md)


if __name__ == "__main__":
    unittest.main()
