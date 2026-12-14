"""Pre-trains SANT host plugins and writes pre-recorded demo telemetry batches.

This script prepares all artifacts needed for the systematic SANT demonstration:
1. Trains ComputeAnomalyDetector and ProcessAllowlistDetector using ClientBatchSimulator.
2. Locks both plugins into DETECTING mode and saves checkpoints to a staging folder
   (demo/pretrained_kb) so config/KB stays clean for initial LEARNING-mode demos.
3. Generates four pre-recorded JSON batch files in demo/recorded_batches to replay
   normal behavior and trigger each detector plugin individually.
"""

import argparse
from datetime import datetime, timedelta
import json
import os
import sys

import numpy as np

# Ensure the repository root is importable when running from any directory.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from santlib.plugins import compute, process_allowlist
from tests.client_simulator import ClientBatchSimulator


def pretrain_compute_plugin(host_name: str, output_kb: str) -> str:
    """Trains, locks, and saves a ComputeAnomalyDetector checkpoint for the given host.

    Args:
        host_name: Target hostname for the host-specific checkpoint directory.
        output_kb: Staging Knowledge Base directory path.

    Returns:
        Filesystem path to the saved checkpoint file.
    """
    # Generate 10 days of realistic baseline compute telemetry.
    simulator = ClientBatchSimulator(days=10)
    learning_batches = simulator.generate_compute_batches()

    extractor = compute.ComputeBatchFeatureExtractor()
    detector = compute.ComputeAnomalyDetector(
        feature_names=extractor.FEATURE_NAMES,
        host_name=host_name,
        n_trees=50,
        height=8,
        window_size=1440,
        threshold_percentile=98.0,
        seed=42,
    )
    detector.kb_path = output_kb

    # Stream baseline batches in LEARNING mode.
    for batch in learning_batches:
        detector.ingest_batch(extractor.transform(batch))

    # Lock model and threshold for DETECTING mode, then serialize to disk.
    detector.lock_for_detection()
    ckpt_path = detector.save_checkpoint()
    print(
        f"Pre-trained ComputeAnomalyDetector for '{host_name}' "
        f"(locked_threshold={detector.locked_threshold:.4f}) -> {ckpt_path}"
    )
    return ckpt_path


def pretrain_process_plugin(host_name: str, output_kb: str) -> str:
    """Trains, locks, and saves a ProcessAllowlistDetector checkpoint for the given host.

    Args:
        host_name: Target hostname for the host-specific checkpoint directory.
        output_kb: Staging Knowledge Base directory path.

    Returns:
        Filesystem path to the saved checkpoint file.
    """
    # Generate 7 days of baseline process telemetry.
    simulator = ClientBatchSimulator(days=7)
    learning_batches = simulator.generate_process_allowlist_batches()

    detector = process_allowlist.ProcessAllowlistDetector(host_name=host_name)
    detector.kb_path = output_kb

    # Stream baseline batches in LEARNING mode.
    for batch in learning_batches:
        detector.ingest_batch(batch)

    # Lock allowlist and weekly distributions for DETECTING mode, then save.
    detector.lock_for_detection()
    ckpt_path = detector.save_checkpoint()
    print(
        f"Pre-trained ProcessAllowlistDetector for '{host_name}' "
        f"(learned={sorted(detector.single_process_stats.keys())}) -> {ckpt_path}"
    )
    return ckpt_path


def _build_batch(
    host_name: str,
    start_time: datetime,
    cpu_values: list[float],
    memory_values: list[float],
    process_list: list[str],
    os_info: dict,
) -> list[dict]:
    """Constructs a 60-event 1-second telemetry batch dictionary list.

    Args:
        host_name: Host identifier attached to every event.
        start_time: Starting datetime for the 60-second window.
        cpu_values: Sequence of 60 CPU utilization percentages.
        memory_values: Sequence of 60 memory utilization percentages.
        process_list: List of running process names.
        os_info: Dictionary with OS name, version, and architecture.

    Returns:
        List of 60 telemetry event dictionaries ready for JSON serialization.
    """
    return [
        {
            "host": host_name,
            "timestamp": (start_time + timedelta(seconds=i)).isoformat(),
            "cpu": round(float(cpu_values[i]), 2),
            "memory": round(float(memory_values[i]), 2),
            "process_list": list(process_list),
            "os": dict(os_info),
        }
        for i in range(60)
    ]


def generate_recorded_batches(host_name: str, output_dir: str) -> list[str]:
    """Creates four pre-recorded JSON batch files for live alert demonstrations.

    Each JSON file stores a list of 60-event batches so replay_batches.py can send
    single-batch or multi-batch scenarios uniformly.

    Args:
        host_name: Host identifier matching the pre-trained checkpoints.
        output_dir: Directory where JSON batch files will be written.

    Returns:
        List of created JSON file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    # Baseline daytime values matching the simulator's 14:00 weekday load curve.
    base_time = datetime(2026, 11, 17, 14, 10, 0)
    normal_cpu = np.clip(58.0 + rng.normal(0.0, 2.0, 60), 0.0, 100.0).tolist()
    normal_mem = np.clip(64.0 + rng.normal(0.0, 0.8, 60), 0.0, 100.0).tolist()
    normal_procs = ["sshd", "nginx", "postgres"]
    allowed_os = {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"}

    scenarios = {
        # Scenario 1: Clean baseline batch -> should trigger zero alerts.
        "01_normal.json": [
            _build_batch(host_name, base_time, normal_cpu, normal_mem, normal_procs, allowed_os)
        ],
        # Scenario 2: Unauthorized OS -> triggers OSAllowlistDetector.
        "02_os_anomaly.json": [
            _build_batch(
                host_name,
                base_time + timedelta(minutes=1),
                normal_cpu,
                normal_mem,
                normal_procs,
                {"name": "FreeBSD", "version": "14.0", "architecture": "amd64"},
            )
        ],
        # Scenario 3: Unseen process -> triggers ProcessAllowlistDetector.
        "03_process_anomaly.json": [
            _build_batch(
                host_name,
                base_time + timedelta(minutes=2),
                normal_cpu,
                normal_mem,
                normal_procs + ["suspicious_process"],
                allowed_os,
            )
        ],
        # Scenario 4: Two consecutive nighttime CPU thrashing batches -> satisfies persist_batches=2.
        "04_compute_anomaly.json": [
            _build_batch(
                host_name,
                datetime(2026, 11, 18, 4, 10 + offset, 0),
                np.clip(
                    50.0 + 45.0 * np.sin(2.0 * np.pi * np.arange(60) / 4.0), 0.0, 100.0
                ).tolist(),
                np.clip(38.0 + rng.normal(0.0, 0.8, 60), 0.0, 100.0).tolist(),
                normal_procs,
                allowed_os,
            )
            for offset in range(2)
        ],
    }

    written_paths = []
    for filename, batches in scenarios.items():
        path = os.path.join(output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(batches, f, indent=2)
        written_paths.append(path)
        print(f"Wrote recorded scenario ({len(batches)} batch(es)) -> {path}")

    return written_paths


def main() -> int:
    """CLI entry point for pre-training demo checkpoints and recorded telemetry."""
    parser = argparse.ArgumentParser(
        description="Pre-train SANT demo plugins and generate recorded anomaly batches."
    )
    parser.add_argument(
        "--host",
        default="demo-host",
        help="Target hostname for checkpoints and recorded batches (default: demo-host).",
    )
    parser.add_argument(
        "--kb-out",
        default=os.path.join(REPO_ROOT, "demo", "pretrained_kb"),
        help="Staging directory for pre-trained checkpoints.",
    )
    parser.add_argument(
        "--batches-out",
        default=os.path.join(REPO_ROOT, "demo", "recorded_batches"),
        help="Output directory for pre-recorded JSON telemetry batches.",
    )
    args = parser.parse_args()

    pretrain_compute_plugin(args.host, args.kb_out)
    pretrain_process_plugin(args.host, args.kb_out)
    generate_recorded_batches(args.host, args.batches_out)
    print("\nPre-training and recorded batch generation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
