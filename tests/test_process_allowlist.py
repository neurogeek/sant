"""Unit and Integration Tests for Process Allowlist Anomaly Detection Plugin.

This test module validates:
1. DailyDistribution:
   * Verification of Welford's online mean and variance algorithm against known values.
   * Normal scoring behavior around the mean (~0.5).
   * High anomaly scores (>0.8) for statistically extreme occurrences.
2. End-to-End Simulation Pipeline:
   * Generation of 7 days of realistic client telemetry via ClientBatchSimulator.
   * Establishing baseline allowlists and weekly hourly distributions in LEARNING mode.
   * Transitioning to locked DETECTING mode.
   * Detection of zero-day/unseen processes (strict allowlist violation, score=1.0).
   * Detection of temporal/frequency anomalies (e.g., weekday tasks running on weekends).
3. Schema Validation:
   * Rejection of invalid or incomplete event batches with InvalidArgumentError.
"""

import unittest
from datetime import datetime

from tests import client_simulator as sim
from santlib.plugins import process_allowlist
from santlib.plugins import plugin_base
from santlib import exceptions


class TestProcessAllowlist(unittest.TestCase):
    """Test suite covering the Process Allowlist Detector and its statistical models."""

    def test_daily_distribution_welford_stats(self):
        """Validates Welford online algorithm math and sigmoid anomaly scoring."""
        dist = process_allowlist.DailyDistribution()
        self.assertEqual(dist.count, 0)
        self.assertEqual(dist.mean, 0.0)
        self.assertEqual(dist.var, 0.0)

        # Sequentially add 3 sample observations: 10, 20, 30
        dist.update(10)
        self.assertEqual(dist.count, 1)
        self.assertEqual(dist.mean, 10.0)

        dist.update(20)
        self.assertEqual(dist.count, 2)
        self.assertEqual(dist.mean, 15.0)

        dist.update(30)
        self.assertEqual(dist.count, 3)
        self.assertEqual(dist.mean, 20.0)

        # Expected population variance of [10, 20, 30]:
        # mean = 20, sum_sq_diff = (10-20)^2 + (20-20)^2 + (30-20)^2 = 100 + 0 + 100 = 200
        # var = 200 / 3 = 66.6667
        self.assertAlmostEqual(dist.var, 66.6667, places=3)

        # Score an observation matching the mean (20):
        # z = (20 - 20) / std = 0 -> score = 1 / (1 + exp(0)) = 0.5.
        score_normal = dist.score(20)
        self.assertAlmostEqual(score_normal, 0.5, places=2)

        # Score an extreme observation (100):
        # z = (100 - 20) / 8.165 = 9.79 -> score approaches 1.0 (alert > 0.8).
        score_high = dist.score(100)
        self.assertGreater(score_high, 0.8)

    def test_process_allowlist_with_client_simulator(self):
        """End-to-end integration test with ClientBatchSimulator.

        Simulates:
        * 7 days (10,080 1-minute batches) of multi-process telemetry.
        * Weekdays observe permanent processes plus a periodic task every 3 hours.
        * Weekends observe only permanent processes.
        * Freezes the learned model and tests detection against:
          1. 'suspicious_process': unseen binary allowlist violation.
          2. 'safe_but_seldom_process': temporal violation on Saturday.
        """
        # Simulate 7 days (1 full week) to train the baseline distribution.
        simulator = sim.ClientBatchSimulator(days=7)
        training_batches = simulator.generate_process_allowlist_batches()
        self.assertEqual(len(training_batches), 7 * 1440)

        detector = process_allowlist.ProcessAllowlistDetector()
        self.assertEqual(detector.get_operating_mode(), plugin_base.LEARNING)

        # Stream training batches through LEARNING mode.
        for batch in training_batches:
            responses = detector.ingest_batch(batch)
            for resp in responses:
                # All training responses must indicate LEARNING with zero alerts.
                self.assertEqual(resp.status, plugin_base.LEARNING)
                self.assertFalse(resp.alert)
                self.assertEqual(resp.anomaly_score, 0.0)

        # Verify all baseline processes were registered in the allowlist.
        self.assertIn("sshd", detector.single_process_stats)
        self.assertIn("nginx", detector.single_process_stats)
        self.assertIn("postgres", detector.single_process_stats)
        self.assertIn("safe_but_seldom_process", detector.single_process_stats)

        # Lock detector baseline for production DETECTING mode.
        detector.lock_for_detection()
        self.assertEqual(detector.get_operating_mode(), plugin_base.DETECTING)

        # Generate anomalous test batches from the simulator.
        anomalous_batches = simulator.inject_process_allowlist_anomalies()
        self.assertGreater(len(anomalous_batches), 0)

        # Verify detection of Anomaly Type 1 (Unseen process: 'suspicious_process').
        # An unapproved executable must trigger an immediate allowlist alert (score=1.0).
        unseen_batch = anomalous_batches[0]
        unseen_responses = detector.ingest_batch(unseen_batch)
        suspicious_alerts = [r for r in unseen_responses if r.culprit == "suspicious_process"]
        self.assertEqual(len(suspicious_alerts), 1)
        self.assertTrue(suspicious_alerts[0].alert)
        self.assertEqual(suspicious_alerts[0].anomaly_score, 1.0)
        self.assertEqual(suspicious_alerts[0].status, plugin_base.DETECTING)

        # Verify detection of Anomaly Type 2 (Temporal violation on weekend)
        # 'safe_but_seldom_process' was trained only on weekdays. Its execution on Saturday (day 5)
        # represents an unexpected temporal execution, which must be flagged.
        for weekend_batch in anomalous_batches[1:]:
            responses = detector.ingest_batch(weekend_batch)
            weekend_alerts = [r for r in responses if "safe_but_seldom_process" in r.culprit]
            self.assertEqual(len(weekend_alerts), 1)
            self.assertTrue(weekend_alerts[0].alert)
            self.assertGreaterEqual(weekend_alerts[0].anomaly_score, process_allowlist.ALERT_THRESHOLD)
            # The culprit indicates process@weekday/hour (e.g. safe_but_seldom_process@5/4).
            self.assertTrue(weekend_alerts[0].culprit.startswith("safe_but_seldom_process@5"))

    def test_process_allowlist_missing_fields_validation(self):
        """Verifies that batches missing required schema fields raise InvalidArgumentError."""
        detector = process_allowlist.ProcessAllowlistDetector()
        # Fail this batch because it is malformed (e.g. doesn't contain 'process_list').
        invalid_batch = [{"timestamp": datetime.now()}]

        with self.assertRaises(exceptions.InvalidArgumentError):
            detector.ingest_batch(invalid_batch)


if __name__ == "__main__":
    unittest.main()
