"""Client Telemetry Batch Simulator for SANT Plugins.

This module simulates realistic system telemetry data produced by SANT clients
for training, testing, and verifying anomaly detection plugins:

1. Process Allowlist Telemetry:
   * Normal operation: Generates multi-process telemetry containing permanent
     daemon services ('sshd', 'nginx', 'postgres') and periodic weekday cron
     tasks ('safe_but_seldom_process' running every 3 hours on Monday-Friday).
   * Injected Anomalies:
     * Zero-Day / Unseen Process: Introduces an unapproved executable name
        ('suspicious_process') to test strict binary allowlisting.
     * Temporal / Weekend Anomaly: Simulates a weekday-only task executing on
        a weekend (Saturday) to test weekly schedule anomaly detection.

2. Compute Resource Telemetry:
   * Normal operation: Generates 60 1-second snapshots per minute batch of CPU
     and RAM utilization percentages. Simulates diurnal load curves (sine/cosine
     oscillation over 24 hours), weekend activity reductions (35% drop), sensor
     noise, and 10-second periodic cron jobs firing every 15 minutes.
   * Injected Anomalies:
     * Rapid Memory Leak: Linear RAM escalation over 15 consecutive minutes.
     * Runaway CPU / Cryptominer: Flat 94% CPU saturation over 10 minutes.
     * CPU Thrashing / Micro-stalls: High-frequency sinusoidal oscillation
        (5% to 95% every 4 seconds) over 8 minutes.
"""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd


class ClientBatchSimulator:
    """Simulates realistic multi-day client telemetry streams for anomaly detection.

    Attributes:
        days: Total duration to simulate in days.
        total_minutes: Total duration expressed in 1-minute batches (days * 60 * 24).
    """

    def __init__(self, days: int = 3):
        """Initializes the batch simulator.

        Args:
            days: Number of days of telemetry to simulate (default: 3).
        """
        self.days = days
        # 1 batch per minute (60 mins * 24 hours = 1440 minutes/day).
        self.total_minutes = days * 60 * 24

    def generate_process_allowlist_batches(self) -> list[list[dict]]:
        """Generates baseline process telemetry batches across the simulation period.

        Simulates realistic system activity:
        * Permanent Daemons: 'sshd', 'nginx', 'postgres' run continuously in every snapshot.
        * Scheduled Tasks: 'safe_but_seldom_process' executes only during weekdays
          (Monday through Friday) every 3 hours (hours 0, 3, 6, 9, 12, 15, 18, 21).
        * Weekends: Only permanent daemons execute.

        Returns:
            List of 1-minute batches, where each batch is a list of 60 1-second
            snapshot dictionaries containing:
                * 'timestamp': datetime representing snapshot collection time.
                * 'process_list': list of running process names.
        """
        permanent_processes = ['sshd', 'nginx', 'postgres']
        seldom_seen_process = ['safe_but_seldom_process']
        timestamps = pd.date_range("2026-11-01", periods=self.total_minutes, freq="1min")
        batches = []

        for idx, ts in enumerate(timestamps):
            snapshots = []

            # Base process list always contains permanent daemons.
            processes_to_record = permanent_processes[:]

            # Scheduled task: runs every 3 hours, strictly on weekdays (weekday < 5).
            if ts.hour % 3 == 0 and ts.weekday() < 5:
                processes_to_record.extend(seldom_seen_process)

            # Generate 60 1-second snapshots for the current 1-minute batch.
            for second in range(60):
                snapshots.append({
                    'timestamp': ts.to_pydatetime() + timedelta(seconds=second),
                    'process_list': processes_to_record,
                })
            batches.append(snapshots)

        return batches

    def inject_process_allowlist_anomalies(self, batches: list | None = None) -> list[list[dict]]:
        """Injects process allowlist and temporal schedule anomalies.

        Produces two distinct anomaly categories:
        1. Zero-Day Binary Allowlist Violation:
           An unauthorized process ('suspicious_process') executes for 1 minute.
           Because this executable was never observed during baseline learning,
           it must trigger an immediate strict allowlist violation (anomaly_score = 1.0).
        2. Temporal Schedule Violation:
           A known weekday-only task ('safe_but_seldom_process') executes on Saturday
           (2026-11-21) across 60 consecutive 1-minute batches (1 hour total).
           Because this process was learned as a weekday-only task, its weekend
           appearance represents a statistically anomalous temporal frequency.

        Args:
            batches: Optional existing batch list to append to (creates new list if None).

        Returns:
            List of batches containing the injected process anomalies.
        """
        anomalous_batches = [] if batches is None else list(batches)

        # -------------------------------------------------------------------------
        # Anomaly 1: Unseen Process (Strict Zero-Trust Allowlist Violation)
        # -------------------------------------------------------------------------
        base_unseen = datetime(2026, 11, 19, 16, 34)
        unseen_batch = []
        for second in range(60):
            unseen_batch.append({
                'timestamp': base_unseen + timedelta(seconds=second),
                'process_list': ['sshd', 'nginx', 'postgres', 'suspicious_process'],
                'is_anomaly': 1,
            })
        anomalous_batches.append(unseen_batch)

        # -------------------------------------------------------------------------
        # Anomaly 2: Temporal Anomaly (Weekday Task Executing on Saturday)
        # 2026-11-21 is a Saturday (weekday index 5).
        # -------------------------------------------------------------------------
        base_timestamp = datetime(2026, 11, 21, 4, 23)
        for minute in range(60):
            # Record 60 consecutive 1-minute batches (1 full hour of weekend activity)
            minute_batch = []
            for second in range(60):
                minute_batch.append({
                    'timestamp': base_timestamp + timedelta(minutes=minute, seconds=second),
                    'process_list': ['sshd', 'nginx', 'postgres', 'safe_but_seldom_process'],
                    'is_anomaly': 1,
                })
            anomalous_batches.append(minute_batch)

        return anomalous_batches

    def generate_compute_batches(self) -> list[dict]:
        """Generates realistic compute telemetry (CPU & RAM utilization) over the simulation.

        Models realistic server operating dynamics:
        1. 24-hour Diurnal Load Cycle:
           Smooth cosine curve reaching lowest utilization at 03:00 and peak at 15:00:
               load = 0.5 * (1 - cos(2 * pi * (hour - 3) / 24))
        2. Weekend Activity Reduction:
           Multiplies diurnal load by 0.65 on Saturdays and Sundays (35% lower traffic).
        3. 1-Second Telemetry Snapshots:
           Generates 60 readings per minute with Gaussian measurement noise:
               CPU = 15.0 + 45.0 * load + N(0, 2.5)  [Range: ~15% at night to ~60% at peak]
               RAM = 38.0 + 28.0 * load + N(0, 1.0)  [Range: ~38% at night to ~66% at peak]
        4. Periodic Scheduled Jobs:
           A 10-second cron burst executes every 15 minutes (at minute % 15 == 0),
           temporarily boosting CPU by +22% and RAM by +4% for seconds 5 through 14.

        Returns:
            List of 1-minute batch dictionaries, each containing:
                - 'timestamp': pd.Timestamp for the batch start.
                - 'cpu': np.ndarray of 60 float values bounded in [0.0, 100.0].
                - 'ram': np.ndarray of 60 float values bounded in [0.0, 100.0].
                - 'is_anomaly': Binary ground truth label (0 for normal baseline).
        """
        timestamps = pd.date_range("2026-11-01", periods=self.total_minutes, freq="1min")
        batches = []

        for idx, ts in enumerate(timestamps):
            # Continuous 24-hour diurnal cycle (trough at 03:00, peak at 15:00).
            hour_float = ts.hour + ts.minute / 60.0
            diurnal = 0.5 * (1 - np.cos(2 * np.pi * (hour_float - 3.0) / 24.0))

            # Weekend traffic dampening (35% reduction on Saturday and Sunday).
            weekend_factor = 0.65 if ts.dayofweek >= 5 else 1.0
            load = diurnal * weekend_factor

            # Synthesize 60 1-second snapshots with realistic baseline noise.
            t = np.arange(60)
            cpu = 15.0 + 45.0 * load + np.random.normal(0, 2.5, 60)
            ram = 38.0 + 28.0 * load + np.random.normal(0, 1.0, 60)

            # Periodic 10-second cron job firing every 15 minutes (seconds 5 to 14).
            if ts.minute % 15 == 0:
                cpu[5:15] += 22.0
                ram[5:15] += 4.0

            batches.append({
                "timestamp": ts,
                "cpu": np.clip(cpu, 0.0, 100.0),
                "ram": np.clip(ram, 0.0, 100.0),
                "is_anomaly": 0,
            })

        return batches

    @staticmethod
    def inject_compute_anomalies(batches: list[dict]) -> list[dict]:
        """Injects three realistic production failure modes into compute telemetry.

        Injected Anomalies:
        1. Rapid Memory Leak (15 consecutive minutes at 20% mark of the stream):
           RAM increases by 2% each minute plus an intra-minute positive slope of 2%,
           simulating unreleased memory buffers without affecting CPU.
           Ground truth: 'is_anomaly' = 1.
        2. Runaway CPU / Cryptominer (10 minutes at 55% mark of the stream):
           CPU saturates to 94% with flat, uncorrelated RAM, simulating a CPU-bound
           runaway thread or unauthorized miner.
           Ground truth: 'is_anomaly' = 1.
        3. CPU Thrashing / Micro-Stalls (8 minutes at 80% mark of the stream):
           Violent 4-second sinusoidal oscillations between 5% and 95% CPU,
           simulating rapid lock contention, process thrashing, or crash loops.
           Ground truth: 'is_anomaly' = 1.

        Args:
            batches: List of detection-phase batch dictionaries to modify in-place.

        Returns:
            The modified list of batches with injected anomalies labeled.
        """
        n = len(batches)
        t = np.arange(60)

        # -------------------------------------------------------------------------
        # Anomaly 1: Rapid Memory Leak (15 minutes at the 20% mark).
        # -------------------------------------------------------------------------
        s1 = int(n * 0.20)
        for offset in range(15):
            b = batches[s1 + offset]
            # Accumulate 2% per minute offset + 2% linear ramp across the 60 seconds
            b["ram"] = np.clip(b["ram"] + (offset * 2.0) + np.linspace(0.0, 2.0, 60), 0.0, 100.0)
            b["is_anomaly"] = 1

        # -------------------------------------------------------------------------
        # Anomaly 2: Runaway CPU / Cryptominer (10 minutes at the 55% mark).
        # -------------------------------------------------------------------------
        s2 = int(n * 0.55)
        for offset in range(10):
            b = batches[s2 + offset]
            # Near 100% saturation with tight variance around 94%
            b["cpu"] = np.clip(94.0 + np.random.normal(0, 1.2, 60), 0.0, 100.0)
            b["is_anomaly"] = 1

        # -------------------------------------------------------------------------
        # Anomaly 3: CPU Thrashing / Micro-stalls (8 minutes at the 80% mark).
        # -------------------------------------------------------------------------
        s3 = int(n * 0.80)
        for offset in range(8):
            b = batches[s3 + offset]
            # Rapid 4-second sinusoidal cycle swinging +/- 45% around 50%.
            oscillation = 45.0 * np.sin(2.0 * np.pi * t / 4.0)
            b["cpu"] = np.clip(50.0 + oscillation, 0.0, 100.0)
            b["is_anomaly"] = 1

        return batches
