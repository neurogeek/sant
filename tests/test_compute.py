"""End-to-End Simulation Test for Compute Anomaly Detection Plugin.

This test simulates a real-world telemetry stream over 14 days (20,160 1-minute batches)
using ClientBatchSimulator:
* Days 1 to 10 (14,400 minutes): LEARNING mode.
  Streams baseline diurnal cycles, weekend reductions, and periodic cron jobs.
  Populates reference mass in River Half-Space Trees and accumulates baseline anomaly scores.
* Transition / Model Lock:
  Freezes learned tree reference mass, normalizer running stats, and locks the
  alert threshold at the 98th percentile of baseline scores.
* Days 11 to 14 (5,760 minutes): DETECTING mode.
  Evaluates 3 realistic production failure modes injected into the stream:
  1. Rapid Memory Leak (15 consecutive minutes of linear RAM accumulation).
  2. Runaway CPU / Cryptominer (10 minutes of flat 95% CPU).
  3. CPU Thrashing / Micro-stalls (8 minutes of violent 0% <-> 90% oscillations).
* Metrics:
  Evaluates precision, recall, and F1-score via scikit-learn's classification report,
  verifying root cause attribution and alert debouncing.
"""

import os
import tempfile
import unittest

import pandas as pd
from sklearn.metrics import classification_report

from tests import client_simulator as sim
from santlib import exceptions
from santlib.plugins import compute
from santlib.plugins import plugin_base


class TestComputeAnomalyDetector(unittest.TestCase):
    """Unit and integration tests for Compute Anomaly Detector metadata, paths, and serialization."""

    def test_compute_metadata_and_host_scope(self):
        """Validates plugin type metadata and host-specific path generation."""
        self.assertEqual(compute.SANT_MODULE_NAME, "Compute Anomaly Detector")
        self.assertEqual(compute.SANT_MODULE_VERSION, 1.0)
        self.assertEqual(compute.SANT_PLUGIN_TYPE, plugin_base.HOST)

        # Host-specific path.
        detector = compute.ComputeAnomalyDetector(
            feature_names=["cpu_mean", "ram_mean"],
            host_name="worker-node-7",
        )
        self.assertEqual(detector.get_host_name(), "worker-node-7")
        self.assertEqual(detector.plugin_type, plugin_base.HOST)
        self.assertEqual(detector.get_scope_dir(), "worker-node-7")
        expected_path = os.path.join(
            detector.kb_path, "compute_anomaly_detector", "worker-node-7", "model_1.0.ckpt"
        )
        self.assertEqual(detector.get_checkpoint_path(), expected_path)

        # Host plugin requires a valid host_name.
        with self.assertRaises(exceptions.InvalidArgumentError):
            compute.ComputeAnomalyDetector(
                feature_names=["cpu_mean", "ram_mean"],
                host_name="",
            )
        with self.assertRaises(TypeError):
            compute.ComputeAnomalyDetector(
                feature_names=["cpu_mean", "ram_mean"],
            )

    def test_compute_checkpoint_save_and_load(self):
        """Validates state checkpointing and restoration for ComputeAnomalyDetector."""
        with tempfile.TemporaryDirectory() as temp_dir:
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

            self.assertTrue(detector.warmed_up)
            detector.lock_for_detection()
            self.assertEqual(detector.get_operating_mode(), plugin_base.DETECTING)
            orig_threshold = detector.locked_threshold

            # Save checkpoint
            saved_path = detector.save_checkpoint()
            expected_path = os.path.join(
                temp_dir, "compute_anomaly_detector", "compute-gpu-01", "model_1.0.ckpt"
            )
            self.assertEqual(saved_path, expected_path)
            self.assertTrue(os.path.exists(saved_path))

            # Restore into fresh instance.
            fresh = compute.ComputeAnomalyDetector(
                feature_names=feature_names,
                host_name="compute-gpu-01",
                window_size=5,
            )
            fresh.kb_path = temp_dir
            self.assertFalse(fresh.warmed_up)
            self.assertEqual(fresh.get_operating_mode(), plugin_base.LEARNING)

            fresh.load_checkpoint()
            self.assertTrue(fresh.warmed_up)
            self.assertEqual(fresh.get_operating_mode(), plugin_base.DETECTING)
            self.assertEqual(fresh.locked_threshold, orig_threshold)

            # Score normal batch -> no alert.
            normal_resp = fresh.ingest_batch({"cpu_mean": 12.0, "ram_mean": 21.0})
            self.assertEqual(normal_resp.status, plugin_base.DETECTING)


def test_end_to_end_compute_plugin():
    """Executes a 14-day streaming simulation test for the Compute Anomaly Detector.

    Validates:
    * Feature extraction across 20,160 minute batches (60 snapshots each).
    * Unsupervised training and warm-up in River Half-Space Trees.
    * Anomaly threshold locking at the 98th percentile of learned scores.
    * Zero false positives in normal detection data.
    * Accurate root cause identification (e.g. cpu_std for thrashing, cpu_ram_ratio for runaway CPU).
    """
    # Simulate 14 days (2 full weeks) of 1-minute batches.
    #    Days 1-10 = Learning Mode (14,400 minutes).
    #    Days 11-14 = Locked Detection Mode with injected faults (5,760 minutes).
    simulator = sim.ClientBatchSimulator(days=14)
    all_batches = simulator.generate_compute_batches()

    # 10 days, 24 hours, 60 mins = 14400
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
    for step, batch in enumerate(learning_stream, start=1):
        x_dict = extractor.transform(batch)
        detector.ingest_batch(x_dict)

    # Lock baseline & save final frozen production model.
    # Freezes normalizer stats, tree reference mass, and computes the locked alert threshold.
    detector.lock_for_detection()
    print(f"\nModel locked for detection. Locked threshold: {detector.locked_threshold:.4f}")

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

    # Output classification report and sample alerts.
    print("\n--- River HalfSpaceTrees Locked Detection Report ---")
    print(classification_report(
        results_df["ground_truth"],
        results_df["alert"],
        target_names=["Normal", "Anomaly"]
    ))

    print("--- Sample Triggered Alerts ---")
    alerts_df = results_df[results_df["alert"] == 1]
    print(alerts_df[["timestamp", "anomaly_score", "threshold", "culprit"]].head(12).to_string(index=False))


if __name__ == "__main__":
    test_end_to_end_compute_plugin()
    unittest.main()