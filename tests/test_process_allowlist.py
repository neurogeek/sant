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

from datetime import datetime
import os

import pytest

from santlib import exceptions
from santlib.plugins import plugin_base, process_allowlist
from tests import client_simulator as sim


class TestProcessAllowlist:
    """Test suite covering the Process Allowlist Detector and its statistical models."""

    def test_daily_distribution_welford_stats(self):
        """Validates Welford online algorithm math and sigmoid anomaly scoring."""
        dist = process_allowlist.DailyDistribution()
        assert dist.count == 0
        assert dist.mean == 0.0
        assert dist.var == 0.0

        # Sequentially add 3 sample observations: 10, 20, 30.
        dist.update(10)
        assert dist.count == 1
        assert dist.mean == 10.0

        dist.update(20)
        assert dist.count == 2
        assert dist.mean == 15.0

        dist.update(30)
        assert dist.count == 3
        assert dist.mean == 20.0

        # Expected population variance of [10, 20, 30] is 200 / 3 = 66.6667.
        assert dist.var == pytest.approx(66.6667, abs=1e-3)

        # Score an observation matching the mean (20): z = 0 -> score = 0.5.
        score_normal = dist.score(20)
        assert score_normal == pytest.approx(0.5, abs=1e-2)

        # Score an extreme observation (100): z = 9.79 -> score approaches 1.0 (> 0.8).
        score_high = dist.score(100)
        assert score_high > 0.8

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
        assert len(training_batches) == 7 * 1440

        detector = process_allowlist.ProcessAllowlistDetector(host_name="test-sim-host")
        assert detector.get_operating_mode() == plugin_base.LEARNING

        # Stream training batches through LEARNING mode.
        for batch in training_batches:
            responses = detector.ingest_batch(batch)
            for resp in responses:
                # All training responses must indicate LEARNING with zero alerts.
                assert resp.status == plugin_base.LEARNING
                assert resp.alert is False
                assert resp.anomaly_score == 0.0

        # Verify all baseline processes were registered in the allowlist.
        assert "sshd" in detector.single_process_stats
        assert "nginx" in detector.single_process_stats
        assert "postgres" in detector.single_process_stats
        assert "safe_but_seldom_process" in detector.single_process_stats

        # Lock detector baseline for production DETECTING mode.
        detector.lock_for_detection()
        assert detector.get_operating_mode() == plugin_base.DETECTING

        # Generate anomalous test batches from the simulator.
        anomalous_batches = simulator.inject_process_allowlist_anomalies()
        assert len(anomalous_batches) > 0

        # Verify detection of Anomaly Type 1 (Unseen process: 'suspicious_process').
        unseen_batch = anomalous_batches[0]
        unseen_responses = detector.ingest_batch(unseen_batch)
        suspicious_alerts = [r for r in unseen_responses if r.culprit == "suspicious_process"]
        assert len(suspicious_alerts) == 1
        assert suspicious_alerts[0].alert is True
        assert suspicious_alerts[0].anomaly_score == 1.0
        assert suspicious_alerts[0].status == plugin_base.DETECTING

        # Verify detection of Anomaly Type 2 (Temporal violation on weekend).
        for weekend_batch in anomalous_batches[1:]:
            responses = detector.ingest_batch(weekend_batch)
            weekend_alerts = [r for r in responses if "safe_but_seldom_process" in r.culprit]
            assert len(weekend_alerts) == 1
            assert weekend_alerts[0].alert is True
            assert weekend_alerts[0].anomaly_score >= process_allowlist.ALERT_THRESHOLD
            # The culprit indicates process@weekday/hour (e.g. safe_but_seldom_process@5/4).
            assert weekend_alerts[0].culprit.startswith("safe_but_seldom_process@5")

    def test_process_allowlist_missing_fields_validation(self):
        """Verifies that batches missing required schema fields raise InvalidArgumentError."""
        detector = process_allowlist.ProcessAllowlistDetector(host_name="test-validator-host")
        # Fail this batch because it is malformed (missing 'process_list').
        invalid_batch = [{"timestamp": datetime.now()}]

        with pytest.raises(exceptions.InvalidArgumentError):
            detector.ingest_batch(invalid_batch)

    def test_process_allowlist_metadata_and_host_scope(self):
        """Validates plugin type metadata and host-specific path generation."""
        assert process_allowlist.SANT_PLUGIN_TYPE == plugin_base.HOST

        # Explicit host name.
        detector = process_allowlist.ProcessAllowlistDetector(host_name="app-server-01")
        assert detector.get_host_name() == "app-server-01"
        assert detector.plugin_type == plugin_base.HOST
        assert detector.get_scope_dir() == "app-server-01"
        expected_path = os.path.join(
            detector.kb_path, "process_allowlist_detector", "app-server-01", "model_1.0.ckpt"
        )
        assert detector.get_checkpoint_path() == expected_path

        # Host plugin requires a valid host_name.
        with pytest.raises(exceptions.InvalidArgumentError):
            process_allowlist.ProcessAllowlistDetector(host_name="")
        with pytest.raises(TypeError):
            process_allowlist.ProcessAllowlistDetector()

    def test_process_allowlist_checkpoint_save_and_load(self, tmp_path):
        """Validates serialization and deserialization of ProcessAllowlistDetector state."""
        temp_dir = str(tmp_path)
        detector = process_allowlist.ProcessAllowlistDetector(host_name="node-42")
        detector.kb_path = temp_dir

        # Learn processes.
        batch = [{"timestamp": datetime(2026, 11, 29, 14, 0), "process_list": ["sshd", "postgres"]}]
        detector.ingest_batch(batch)
        detector.lock_for_detection()
        assert detector.get_operating_mode() == plugin_base.DETECTING

        # Save checkpoint.
        saved_path = detector.save_checkpoint()
        expected_path = os.path.join(
            temp_dir, "process_allowlist_detector", "node-42", "model_1.0.ckpt"
        )
        assert saved_path == expected_path
        assert os.path.exists(saved_path)

        # Restore into a fresh instance.
        fresh = process_allowlist.ProcessAllowlistDetector(host_name="node-42")
        fresh.kb_path = temp_dir
        assert len(fresh.single_process_stats) == 0
        assert fresh.get_operating_mode() == plugin_base.LEARNING

        fresh.load_checkpoint()
        assert fresh.get_operating_mode() == plugin_base.DETECTING
        assert "sshd" in fresh.single_process_stats
        assert "postgres" in fresh.single_process_stats

        # Ingest known process -> no alerts.
        known_resp = fresh.ingest_batch(
            [{"timestamp": datetime(2026, 11, 29, 14, 0), "process_list": ["sshd"]}]
        )
        assert known_resp[0].alert is False

        # Ingest unknown process -> allowlist violation alert.
        unseen_resp = fresh.ingest_batch(
            [{"timestamp": datetime(2026, 11, 29, 14, 0), "process_list": ["malware"]}]
        )
        assert unseen_resp[0].alert is True
        assert unseen_resp[0].culprit == "malware"
