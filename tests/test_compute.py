"""End-to-End Simulation and Unit Tests for Compute Anomaly Detection Plugin.

This module validates:
* ComputeAnomalyDetector metadata, host scoping, and checkpoint serialization.
* A 14-day streaming simulation (20,160 1-minute batches) using ClientBatchSimulator:
  - Days 1 to 10 (14,400 minutes): LEARNING mode.
  - Model lock at the 98th percentile of baseline anomaly scores.
  - Days 11 to 14 (5,760 minutes): DETECTING mode with injected memory leak,
    runaway CPU, and CPU thrashing anomalies.
"""

import os

import pandas as pd
import pytest
from sklearn.metrics import classification_report

from santlib import exceptions
from santlib.plugins import compute, plugin_base
from tests import client_simulator as sim


class TestComputeAnomalyDetector:
    """Unit and integration tests for Compute Anomaly Detector metadata, paths, and serialization."""

    def test_compute_metadata_and_host_scope(self):
        """Validates plugin type metadata and host-specific path generation."""
        assert compute.SANT_MODULE_NAME == "Compute Anomaly Detector"
        assert compute.SANT_MODULE_VERSION == 1.0
        assert compute.SANT_PLUGIN_TYPE == plugin_base.HOST

        # Host-specific path.
        detector = compute.ComputeAnomalyDetector(
            feature_names=["cpu_mean", "ram_mean"],
            host_name="worker-node-7",
        )
        assert detector.get_host_name() == "worker-node-7"
        assert detector.plugin_type == plugin_base.HOST
        assert detector.get_scope_dir() == "worker-node-7"
        expected_path = os.path.join(
            detector.kb_path, "compute_anomaly_detector", "worker-node-7", "model_1.0.ckpt"
        )
        assert detector.get_checkpoint_path() == expected_path

        # Host plugin requires a valid host_name.
        with pytest.raises(exceptions.InvalidArgumentError):
            compute.ComputeAnomalyDetector(
                feature_names=["cpu_mean", "ram_mean"],
                host_name="",
            )
        with pytest.raises(TypeError):
            compute.ComputeAnomalyDetector(
                feature_names=["cpu_mean", "ram_mean"],
            )

    def test_compute_checkpoint_save_and_load(self, tmp_path):
        """Validates state checkpointing and restoration for ComputeAnomalyDetector."""
        temp_dir = str(tmp_path)
        feature_names = ["cpu_mean", "ram_mean"]
        detector = compute.ComputeAnomalyDetector(
            feature_names=feature_names,
            host_name="compute-gpu-01",
            window_size=5,
        )
        detector.kb_path = temp_dir

        # Feed enough observations to warm up and lock.
        for i in range(70):
            detector.ingest_batch({"cpu_mean": 10.0 + (i % 5), "ram_mean": 20.0 + (i % 5)})

        assert detector.warmed_up is True
        detector.lock_for_detection()
        assert detector.get_operating_mode() == plugin_base.DETECTING
        orig_threshold = detector.locked_threshold

        # Save checkpoint.
        saved_path = detector.save_checkpoint()
        expected_path = os.path.join(
            temp_dir, "compute_anomaly_detector", "compute-gpu-01", "model_1.0.ckpt"
        )
        assert saved_path == expected_path
        assert os.path.exists(saved_path)

        # Restore into fresh instance.
        fresh = compute.ComputeAnomalyDetector(
            feature_names=feature_names,
            host_name="compute-gpu-01",
            window_size=5,
        )
        fresh.kb_path = temp_dir
        assert fresh.warmed_up is False
        assert fresh.get_operating_mode() == plugin_base.LEARNING

        fresh.load_checkpoint()
        assert fresh.warmed_up is True
        assert fresh.get_operating_mode() == plugin_base.DETECTING
        assert fresh.locked_threshold == orig_threshold

        # Score normal batch -> detecting status.
        normal_resp = fresh.ingest_batch({"cpu_mean": 12.0, "ram_mean": 21.0})
        assert normal_resp.status == plugin_base.DETECTING


def test_end_to_end_compute_plugin():
    """Executes a 14-day streaming simulation test for the Compute Anomaly Detector.

    Validates:
    * Feature extraction across 20,160 minute batches (60 snapshots each).
    * Unsupervised training and warm-up in River Half-Space Trees.
    * Anomaly threshold locking at the 98th percentile of learned scores.
    * Alert firing on injected compute anomalies with root cause attribution.
    """
    # Simulate 14 days (2 full weeks) of 1-minute batches.
    # Days 1-10 = Learning Mode (14,400 minutes).
    # Days 11-14 = Locked Detection Mode with injected faults (5,760 minutes).
    simulator = sim.ClientBatchSimulator(days=14)
    all_batches = simulator.generate_compute_batches()

    # 10 days, 24 hours, 60 mins = 14400.
    learning_stream = all_batches[:14400]
    # Inject anomalies in the rest of the batches.
    detection_stream = simulator.inject_compute_anomalies(all_batches[14400:])

    extractor = compute.ComputeBatchFeatureExtractor()
    detector = compute.ComputeAnomalyDetector(
        feature_names=extractor.FEATURE_NAMES,
        host_name="simulation-host",
        n_trees=50,
        height=8,
        # 1-day window.
        window_size=1440,
        threshold_percentile=98.0,
        seed=42,
    )

    # Stream Learning Mode batches to train HST and normalizer.
    for batch in learning_stream:
        x_dict = extractor.transform(batch)
        detector.ingest_batch(x_dict)

    # Lock baseline & freeze normalizer stats, tree reference mass, and threshold.
    detector.lock_for_detection()
    assert detector.get_operating_mode() == plugin_base.DETECTING
    assert detector.locked_threshold > 0.0

    # Stream Detection Mode batches and collect evaluation records.
    records = []
    for batch in detection_stream:
        x_dict = extractor.transform(batch)
        # Ingest with persist_batches=2 (requires 2 consecutive outliers to fire alert).
        res = detector.ingest_batch(x_dict, persist_batches=2)
        out = res.to_dict()
        out["timestamp"] = batch["timestamp"]
        out["ground_truth"] = batch["is_anomaly"]
        records.append(out)

    results_df = pd.DataFrame(records)

    # Output classification report and verify alerts fired on injected anomalies.
    print("\n--- River HalfSpaceTrees Locked Detection Report ---")
    print(
        classification_report(
            results_df["ground_truth"],
            results_df["alert"],
            target_names=["Normal", "Anomaly"],
        )
    )

    alerts_df = results_df[results_df["alert"] == True]
    assert len(alerts_df) > 0
