"""Process Allowlist and Temporal Frequency Anomaly Detection Plugin.

This module implements a hybrid process monitoring plugin for SANT:
1. Strict Allowlist:
   During LEARNING mode, the detector observes and registers all legitimate
   processes executing across client systems. In DETECTING mode, any process
   that was never observed during learning triggers an immediate allowlist
   violation alert (anomaly score = 1.0).

2. Temporal Frequency Anomaly Detection:
   For known processes, the detector tracks hourly occurrence rates across
   each day of the week (7 days x 24 hours = 168 time buckets) using Welford's
   algorithm for online mean and variance updates. In DETECTING mode, each
   process execution is scored against its historical distribution for that
   specific day and hour, detecting processes that run at unusual times
   (e.g., weekday maintenance tasks running on a weekend) or at anomalous rates.
"""

from collections import defaultdict
from datetime import datetime
import pandas as pd

from santlib import exceptions
from santlib.welford import ScalarWelfordNormalizer
from santlib.plugins import plugin_base

# SANT Plugin metadata.
# This plug-in emits multiple responses (one per process).
SANT_MODULE_NAME = 'Process Allowlist Detector'
SANT_MODULE_VERSION = 1.0
SANT_CLIENT_FIELDS = ['timestamp', 'process_list']
SANT_MODULE_RESPONSES = plugin_base.MULTIPLE_RESPONSES
SANT_PLUGIN_TYPE = plugin_base.HOST

# Threshold for temporal/frequency anomaly alerts (0.0 to 1.0 scale).
ALERT_THRESHOLD = 0.8

# DailyDistribution alias for backwards compatibility
DailyDistribution = ScalarWelfordNormalizer


class SingleProcessDistribution:
    """Maintains weekly temporal distributions for a single process.

    Implements weekly-hourly buckets (168 (7 * 24) buckets): 7 days (0=Monday through 6=Sunday) and 24 hours.
    (0 through 23), tracking a separate ScalarWelfordNormalizer distribution for each day/hour pair.

    Attributes:
        name: Executable or process name (e.g. 'sshd', 'nginx').
        daily_distribution: Dict mapping bucket keys ('weekday/hour') to ScalarWelfordNormalizer instance.
    """

    def __init__(self, name: str):
        """Initializes 168 hourly distribution buckets for the process.

        Args:
            name: The process name to track.
        """
        self.name = name
        # 7 days of the week (0=Mon .. 6=Sun) x 24 hours (0..23) = 168 buckets.
        keys = [f'{d}/{h}' for d in range(7) for h in range(24)]
        # One distribution per bucket.
        self.daily_distribution = {k: ScalarWelfordNormalizer() for k in keys}

    def _get_key(self, ts: datetime) -> str:
        """Derives the bucket key 'weekday/hour' from a datetime object.

            Used for internally naming the buckets.
        """
        return f'{ts.weekday()}/{ts.hour}'

    def _summarize(self, occurrences: list[datetime]) -> dict[str, int]:
        """Aggregates a list of timestamps into counts per 'weekday/hour' bucket."""
        count = defaultdict(int)
        for occurrence in occurrences:
            key = self._get_key(occurrence)
            count[key] += 1
        return count

    def record(self, occurrences: list[datetime]):
        """Records a list of process occurrence timestamps into their respective buckets.

        Args:
            occurrences: List of datetime instances when this process was seen.
        """
        for hour_day, totals in self._summarize(occurrences).items():
            self.daily_distribution[hour_day] += totals

    def record_instance(self, occurrence: datetime):
        """Convenience method to record a single timestamp occurrence."""
        key = self._get_key(occurrence)
        self.daily_distribution[key] += 1

    def score(self, occurrences: list[datetime]) -> dict[str, float]:
        """Scores process occurrences across time buckets against historical distributions.

        Args:
            occurrences: List of datetime instances when this process was seen in the batch.

        Returns:
            Dict mapping 'process_name@weekday/hour' to anomaly scores [0.0, 1.0].
        """
        scores = {}
        for hour_day, totals in self._summarize(occurrences).items():
            score = self.daily_distribution[hour_day].score(totals)
            scores[f'{self.name}@{hour_day}'] = score
        return scores

    def get_name(self) -> str:
        """Returns the process name."""
        return self.name


class ProcessAllowlistDetector(plugin_base.SANT_Plugin):
    """SANT Plugin detecting unauthorized processes and temporal execution anomalies.

    Operating Modes:
    * LEARNING: Registers legitimate processes into the allowlist and updates
      their historical occurrence distributions across weekday/hour buckets.
      Emits non-alerting responses.
    * DETECTING: Read-only evaluation against the frozen allowlist:
      1. If a process was NEVER seen during learning, immediately emits a critical
         allowlist violation alert (alert=True, anomaly_score=1.0).
      2. If a process is known, evaluates whether its frequency in the current time
         bucket exceeds the historical threshold (alert=True if score >= ALERT_THRESHOLD).
    """

    def __init__(self, host_name: str):
        """Initializes the Process Allowlist Detector.

        Args:
            host_name: Required identifier of the host machine being monitored.
        """
        if not host_name:
            raise exceptions.InvalidArgumentError(
                "ProcessAllowlistDetector is a HOST-type plugin and requires a valid host_name."
            )
        super().__init__(
            SANT_MODULE_NAME,
            SANT_CLIENT_FIELDS,
            SANT_MODULE_VERSION,
            host_name=host_name,
        )
        self.single_process_stats: dict[str, SingleProcessDistribution] = {}

    def lock_for_detection(self):
        """Transitions the detector from LEARNING mode to DETECTING mode."""
        self.set_operating_mode(plugin_base.DETECTING)

    def ingest_batch(self, x_raw: list[dict]) -> list[plugin_base.SANT_Plugin_Resp]:
        """Processes a batch of SANT client events (typically 60 1-second snapshots).

        Workflow:
        1. Validates that all events contain required fields ('timestamp', 'process_list').
        2. Aggregates process occurrences across all 60 snapshots in the batch.
        3. Evaluates each distinct process:
           * In LEARNING mode: registers new processes and updates frequency distributions.
           * In DETECTING mode: raises strict allowlist alerts for unknown processes,
             and scores known processes against their temporal baseline.

        Args:
            x_raw: List of event dicts, each containing 'timestamp' and 'process_list'.

        Returns:
            List of SANT_Plugin_Resp objects (one per distinct process in the batch).

        Raises:
            exceptions.InvalidArgumentError: If x_raw is not a list or missing required fields.
        """
        if not isinstance(x_raw, list):
            raise exceptions.InvalidArgumentError(f"{self.name} expects a list of event dicts.")

        responses = []
        batch_summary = defaultdict(list)

        # Validate fields and aggregate timestamps per process across the batch.
        for event in x_raw:
            for field in SANT_CLIENT_FIELDS:
                if field not in event:
                    raise exceptions.InvalidArgumentError(
                        f"{__name__} expects {SANT_CLIENT_FIELDS} but found {list(event.keys())}"
                    )

            ts_raw = event['timestamp']
            ts = pd.to_datetime(ts_raw).to_pydatetime()
            process_list = event['process_list']

            # Handle both lists of strings and single string process names defensively.
            if isinstance(process_list, str):
                process_list = [process_list]

            for process in process_list:
                batch_summary[process].append(ts)

        mode = self.get_operating_mode()

        # Evaluate each observed process in this batch.
        for process, timestamps in batch_summary.items():
            # For processes we haven't seen yet.
            if process not in self.single_process_stats:
                if mode == plugin_base.LEARNING:
                    # Register new legitimate process in allowlist and record occurrence.
                    self.single_process_stats[process] = SingleProcessDistribution(process)
                    self.single_process_stats[process].record(timestamps)
                    responses.append(plugin_base.SANT_Plugin_Resp(
                        status=plugin_base.LEARNING, alert=False, anomaly_score=0.0,
                        threshold=0.0, culprit=''
                    ))
                else:
                    # While in DETECTING mode, raise an alert for processes we didn't see during LEARNING.
                    responses.append(plugin_base.SANT_Plugin_Resp(
                        status=plugin_base.DETECTING, alert=True, anomaly_score=1.0,
                        threshold=ALERT_THRESHOLD, culprit=process
                    ))
                continue

            # For process we have seen before.
            if mode == plugin_base.LEARNING:
                # Update existing process distribution.
                self.single_process_stats[process].record(timestamps)
                responses.append(plugin_base.SANT_Plugin_Resp(
                    status=plugin_base.LEARNING, alert=False, anomaly_score=0.0,
                    threshold=0.0, culprit=''
                ))
            else:
                # In DETECTING mode, score frequency against historical distribution for this hour/day.
                scores = self.single_process_stats[process].score(timestamps)
                for key, score in scores.items():
                    responses.append(plugin_base.SANT_Plugin_Resp(
                        status=plugin_base.DETECTING,
                        alert=(score >= ALERT_THRESHOLD),
                        anomaly_score=score,
                        threshold=ALERT_THRESHOLD,
                        culprit=key
                    ))

        return responses
