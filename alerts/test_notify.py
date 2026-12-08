"""Unit tests for alerts/notify.py."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from alerts.notify import (
    evaluate_entity_alerts,
    evaluate_source_alerts,
    format_alert_message,
    send_webhook_alert,
)


class TestAlertsNotify(unittest.TestCase):
    def test_evaluate_entity_alerts_filters_escalating(self):
        summaries = [
            {
                "entity_id": 1,
                "canonical_name": "USD/INR",
                "criticality_score": 0.78,
                "criticality_status": "ESCALATING",
                "latest_drift": -0.45,
            },
            {
                "entity_id": 2,
                "canonical_name": "Nifty 50",
                "criticality_score": 0.25,
                "criticality_status": "STABLE",
                "latest_drift": 0.05,
            },
        ]
        alerts = evaluate_entity_alerts(summaries, threshold=0.65)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["alert_type"], "ESCALATING_ENTITY")
        self.assertEqual(alerts[0]["severity"], "high")

    def test_evaluate_source_alerts_filters_blocked(self):
        profiles = [
            SimpleNamespace(outlet="bbc.com", status="authenticated", trust_score=0.85, drift_incidents=0),
            SimpleNamespace(outlet="spin.example.com", status="blocked", trust_score=0.18, drift_incidents=7),
        ]
        alerts = evaluate_source_alerts(profiles)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["outlet"], "spin.example.com")

    def test_format_and_send_webhook_alert(self):
        alerts = [
            {
                "alert_type": "QUARANTINED_SOURCE",
                "severity": "medium",
                "title": "Quarantined outlet: spin.example.com",
                "detail": "Trust 0.180 | Drift incidents: 7",
                "score": 0.82,
            }
        ]
        msg = format_alert_message(alerts)
        self.assertIn("spin.example.com", msg)

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        with patch("alerts.notify.requests.post", return_value=mock_resp) as mock_post:
            ok = send_webhook_alert("https://hooks.example.com/test", alerts)
        self.assertTrue(ok)
        mock_post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
