"""Unit tests for pipeline_runner.py orchestration and error boundaries."""

import unittest
from unittest.mock import patch

from pipeline_runner import _safe_step, run_once


class TestPipelineRunner(unittest.TestCase):
    def test_safe_step_catches_exceptions(self):
        def _boom():
            raise RuntimeError("stage failed")

        self.assertFalse(_safe_step("failing_stage", _boom))
        self.assertTrue(_safe_step("ok_stage", lambda: None))

    def test_run_once_skip_ml(self):
        with (
            patch("pipeline_runner.run_ingestion_stage") as mock_ingest,
            patch("preprocessing.clean.process_batch") as mock_clean,
            patch("consensus.aggregate.process_batch") as mock_cons,
            patch("alerts.notify.dispatch_alerts") as mock_alerts,
        ):
            outcomes = dict(run_once(skip_ml=True))

        mock_ingest.assert_called_once()
        mock_clean.assert_called_once()
        mock_cons.assert_called_once()
        mock_alerts.assert_called_once()
        self.assertEqual(
            outcomes,
            {
                "ingestion": True,
                "preprocessing": True,
                "consensus": True,
                "alerts": True,
            },
        )


if __name__ == "__main__":
    unittest.main()
