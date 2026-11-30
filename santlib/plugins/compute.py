"""Streaming Compute Telemetry Anomaly Detection Plugin.

This module implements an online anomaly detector for compute resources (CPU and RAM)
using River's Half-Space Trees (HST) streaming algorithm.

Architecture & Workflow:
1. Feature Extraction (ComputeBatchFeatureExtractor):
   Summarizes 60 1-second telemetry snapshots into 16 engineered features:
   * CPU & RAM aggregations: mean, standard deviation, min, max, 95th percentile.
   * Intraminute rate of change (linear regression slope over the 60s window).
   * Interaction metric: CPU-to-RAM ratio.
   * Temporal cyclical encodings: sine and cosine of the hour of day.
   * Calendar indicator: weekend vs. weekday flag.

2. Online Normalization (Welford normalizer):
   Half-Space Trees require all feature inputs to strictly reside in [0.0, 1.0].
   Unbounded metrics are normalized using Welford's single-pass online mean and variance,
   then mapped to (0, 1) via a scaled logistic sigmoid transformation:
       z = (val - mean) / std
       u = 1 / (1 + exp(-0.8 * z))

3. Incremental Isolation Forest (ComputeAnomalyDetector):
   * LEARNING mode: River HST incrementally updates tree mass distributions and
     scores each observation against prior window mass.
   * Warm-up: Once HST accumulates reference mass (2 * window_size observations),
     baseline anomaly scores are recorded.
   * DETECTING mode (Production Lock): The model baseline, normalizer statistics,
     and anomaly score threshold (e.g. 98th percentile of baseline scores) are frozen.
     Subsequent batches are scored strictly read-only with zero mutation.
   * Debounce Filter: Alerts require `persist_batches` consecutive outlier scores
     to suppress transient noise spikes.
   * Root Cause Attribution: Flags the metric feature exhibiting the highest z-score
     distance from its learned mean.
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from river import anomaly

from santlib import exceptions
from santlib.welford import MultivariateWelfordNormalizer
from santlib.plugins import plugin_base
from santlib.plugins.plugin_base import SANT_Plugin, SANT_Plugin_Resp

# Sentinel for required host_name argument validation.
_REQUIRED: Any = object()

# Required SANT Plug-in metadata.
SANT_MODULE_NAME = 'Compute Anomaly Detector'
SANT_MODULE_VERSION = 1.0
SANT_MODULE_RESPONSES = plugin_base.SINGLE_RESPONSE
SANT_CLIENT_FIELDS = ['timestamp', 'cpu', 'memory']
SANT_PLUGIN_TYPE = plugin_base.HOST

# This plug-in depends on telemetry aggregated across a 60-second window.
# Each batch contains 60 1-second telemetry readings.
BATCH_SIZE = 60


class ComputeBatchFeatureExtractor:
    """Extracts summary and cyclical time features from batches of client compute telemetry.

    Aggregates 1-minute batches (60 1-second snapshots of CPU and RAM percentages) into
    16 engineered features designed for multidimensional anomaly detection.
    """

    FEATURE_NAMES = [
        "cpu_mean",       # Mean CPU utilization across the batch (%).
        "cpu_std",        # Standard deviation of CPU utilization (%).
        "cpu_min",        # Minimum CPU utilization (%).
        "cpu_max",        # Maximum CPU utilization (%).
        "cpu_p95",        # 95th percentile of CPU utilization (%).
        "cpu_slope",      # Rate of change / linear slope of CPU across 60 seconds.
        "ram_mean",       # Mean RAM utilization across the batch (%).
        "ram_std",        # Standard deviation of RAM utilization (%).
        "ram_min",        # Minimum RAM utilization (%).
        "ram_max",        # Maximum RAM utilization (%).
        "ram_p95",        # 95th percentile of RAM utilization (%).
        "ram_slope",      # Rate of change / linear slope of RAM across 60 seconds.
        "cpu_ram_ratio",  # CPU-to-RAM ratio: captures divergence between compute and memory.
        "hour_sin",       # Sine of hour-of-day: continuous 24h cyclical time encoding.
        "hour_cos",       # Cosine of hour-of-day: continuous 24h cyclical time encoding.
        "is_weekend",     # Binary indicator (1.0 = Saturday/Sunday, 0.0 = Monday-Friday).
    ]

    def __init__(self):
        """Precomputes fixed time-axis constants for O(1) linear regression slope calculations."""
        # For a fixed window of BATCH_SIZE (60 points), the centered time axis is constant.
        # Its sum of squared deviations does not change between batches.
        # Precomputing these values avoids redundant linear algebra operations per batch.
        self._time_axis = np.arange(BATCH_SIZE, dtype=np.float64)
        self._time_axis_centered_around_mean = self._time_axis - self._time_axis.mean()
        self._time_axis_variance = np.sum(self._time_axis_centered_around_mean ** 2)

    def _slope(self, arr: np.ndarray) -> float:
        """Calculates the ordinary least-squares (OLS) slope: dy/dt over the 60s window."""
        return float(np.sum(
            self._time_axis_centered_around_mean * (arr - arr.mean())) / self._time_axis_variance)

    def transform(self, batch: dict) -> dict[str, float]:
        """Extracts 16 statistical and temporal features from a single 60s telemetry batch.

        Args:
            batch: Dictionary containing:
                - 'cpu': Array-like of 60 CPU percentage readings [0.0, 100.0].
                - 'ram': Array-like of 60 RAM percentage readings [0.0, 100.0].
                - 'timestamp': pd.Timestamp or datetime representing batch start time.

        Returns:
            Dict mapping feature names to extracted float values.
        """
        cpu = np.asarray(batch["cpu"], dtype=np.float64)
        ram = np.asarray(batch["ram"], dtype=np.float64)
        timestamp: pd.Timestamp = pd.to_datetime(batch["timestamp"])

        # Cyclical Hour Encoding:
        # Standard integer hours (0-23) present an artificial discontinuity between 23:59 and 00:00.
        # Projecting the fractional hour onto a 24-hour circle using sin/cos preserves cyclical continuity.
        hour_float = timestamp.hour + timestamp.minute / 60.0
        hour_sin = float(np.sin(2.0 * np.pi * hour_float / 24.0))
        hour_cos = float(np.cos(2.0 * np.pi * hour_float / 24.0))

        # Calendar indicator for weekday vs. weekend operating regimes.
        day_idx = getattr(timestamp, 'day_of_week', getattr(timestamp, 'dayofweek', 0))
        is_weekend = 1.0 if day_idx >= 5 else 0.0

        # CPU and RAM aggregates.
        cpu_mean = float(np.mean(cpu))
        ram_mean = float(np.mean(ram))
        cpu_ram_ratio = cpu_mean / (ram_mean + 1e-5)

        values = [
            cpu_mean,
            float(np.std(cpu)),
            float(np.min(cpu)),
            float(np.max(cpu)),
            float(np.percentile(cpu, 95)),
            self._slope(cpu),
            ram_mean,
            float(np.std(ram)),
            float(np.min(ram)),
            float(np.max(ram)),
            float(np.percentile(ram, 95)),
            self._slope(ram),
            cpu_ram_ratio,
            hour_sin,
            hour_cos,
            is_weekend,
        ]
        return dict(zip(self.FEATURE_NAMES, values))


class ComputeAnomalyDetector(SANT_Plugin):
    """Incremental River HalfSpaceTrees compute anomaly detector.

    Operating Lifecycle:
    1. LEARNING Mode:
       * Streams telemetry through the normalizer and River HST.
       * Each sample is scored against the prior reference mass distribution before being
         learned.
       * Once the HST warm-up requirement (2 * window_size observations) is reached,
         anomaly scores are collected to form an empirical baseline distribution.
    2. Model Lock (`lock_for_detection`):
       * Computes the anomaly threshold at `threshold_percentile` (e.g. 98th percentile).
       * Freezes tree reference mass, normalizer statistics, and threshold.
       * Switches mode to DETECTING.
    3. DETECTING Mode:
       * Evaluates streaming samples strictly read-only against the frozen threshold.
       * Applies persistence debouncing: an alert fires only if `persist_batches`
         consecutive outliers occur.
       * Identifies root cause by finding the metric feature with the largest z-score.
    """

    def __init__(
        self,
        feature_names: Optional[list[str]] = None,
        host_name: Any = _REQUIRED,
        n_trees: int = 50,
        height: int = 8,
        window_size: int = 1440,
        threshold_percentile: float = 98.0,
        seed: int = 42,
    ):
        """Initializes the River Half-Space Trees anomaly detector.

        Args:
            feature_names: Optional list of feature names extracted by ComputeBatchFeatureExtractor.
                Defaults to the 16 features defined in ComputeBatchFeatureExtractor.FEATURE_NAMES.
            host_name: Required identifier of the host machine being monitored.
            n_trees: Number of random half-space trees in the ensemble (default: 50).
            height: Maximum tree depth (default: 8, yields 2^8 = 256 leaves per tree).
            window_size: Observation window for sliding reference mass (default: 1440 = 24h).
            threshold_percentile: Percentile of baseline scores used as alert threshold (default: 98.0).
            seed: Random seed for reproducible tree construction.
        """
        if host_name is _REQUIRED:
            raise TypeError("ComputeAnomalyDetector missing required argument: 'host_name'.")
        if not host_name:
            raise exceptions.InvalidArgumentError(
                "ComputeAnomalyDetector is a HOST-type plugin and requires a valid host_name."
            )
        if feature_names is None:
            feature_names = list(ComputeBatchFeatureExtractor.FEATURE_NAMES)
        super().__init__(
            SANT_MODULE_NAME,
            SANT_CLIENT_FIELDS,
            SANT_MODULE_VERSION,
            host_name=host_name,
        )

        self.feature_names = feature_names
        self.window_size = window_size
        self.threshold_percentile = threshold_percentile

        # Explicit (0.0, 1.0) bounds matching Welford normalizer output.
        limits = {f: (0.0, 1.0) for f in feature_names}
        self.hst = anomaly.HalfSpaceTrees(
            n_trees=n_trees,
            height=height,
            window_size=window_size,
            limits=limits,
            seed=seed,
        )

        # Start in LEARNING mode.
        self.mode = plugin_base.LEARNING
        self.normalizer = MultivariateWelfordNormalizer(feature_names, initial_var=1.0)

        self.total_batches = 0
        self.learning_scores: list[float] = []
        self.locked_threshold: float | None = None
        self.consecutive_anomalies = 0

    @property
    def warmed_up(self) -> bool:
        """Indicates whether HST has completed its initial warm-up phase (2 * window_size)."""
        return self.total_batches >= (2 * self.window_size)

    def set_operating_mode(self, operating_mode: int):
        """Sets operating mode on the detector."""
        super().set_operating_mode(operating_mode)
        self.mode = operating_mode

    def lock_for_detection(self):
        """Freezes learned tree mass and anomaly score threshold.

        Must be called after sufficient learning mode observations (at least 2 * window_size + 50)
        to ensure reference mass and score distributions are fully populated.
        """
        assert len(self.learning_scores) >= 50, (
            f"Not enough post-warmup learning batches ({len(self.learning_scores)}). "
            f"Run LEARNING mode for at least {2 * self.window_size + 50} batches before locking."
        )
        self.locked_threshold = float(np.percentile(self.learning_scores, self.threshold_percentile))
        self.learning_scores.clear()
        self.consecutive_anomalies = 0
        self.set_operating_mode(plugin_base.DETECTING)
        self.mode = plugin_base.DETECTING

    def ingest_batch(self, x_raw: Union[dict, list], persist_batches: int = 2) -> SANT_Plugin_Resp:
        """Ingests a feature dictionary or telemetry event list and returns an evaluation response.

        * LEARNING Mode:
          Updates normalizer statistics, scores normalized features, updates tree structure,
          and records baseline scores post-warmup. Always returns non-alerting SANT_Plugin_Resp.
        * DETECTING Mode:
          Scores normalized features against frozen Welford statistics, scores against frozen HST,
          checks locked threshold. Fires alert if outlier count >= persist_batches and attributes
          culprit feature.

        Args:
            x_raw: Raw feature dict from ComputeBatchFeatureExtractor.transform(), or a list of
                60 1-second telemetry event dictionaries.
            persist_batches: Number of consecutive outlier batches required before alerting.

        Returns:
            SANT_Plugin_Resp indicating status, alert flag, anomaly score, threshold, and culprit.
        """
        if isinstance(x_raw, list):
            extractor = ComputeBatchFeatureExtractor()
            batch_slice = x_raw[:BATCH_SIZE]
            batch_dict = {
                "cpu": [e.get("cpu", 0.0) for e in batch_slice],
                "ram": [e.get("ram", e.get("memory", 0.0)) for e in batch_slice],
                "timestamp": batch_slice[0].get("timestamp") if batch_slice and "timestamp" in batch_slice[0] else pd.Timestamp.now(),
            }
            x_raw = extractor.transform(batch_dict)

        if self.mode == plugin_base.LEARNING:
            self.total_batches += 1
            self.normalizer.update(x_raw)
            x_unit = self.normalizer.score(x_raw)

            # Score BEFORE learn_one() so sample is evaluated against prior reference mass.
            anomaly_score = float(self.hst.score_one(x_unit))
            self.hst.learn_one(x_unit)

            if self.warmed_up:
                self.learning_scores.append(anomaly_score)

            return SANT_Plugin_Resp(
                status=plugin_base.LEARNING, alert=False, anomaly_score=anomaly_score,
                threshold=0.0, culprit=''
            )

        # LOCKED DETECTION MODE: No more model modifications.
        x_unit = self.normalizer.score(x_raw)
        anomaly_score = float(self.hst.score_one(x_unit))

        is_outlier = anomaly_score > self.locked_threshold
        self.consecutive_anomalies = (self.consecutive_anomalies + 1) if is_outlier else 0

        # Alert sensitivity filter: require persist_batches consecutive outliers to alert.
        alert = bool(self.consecutive_anomalies >= persist_batches)
        culprit = "none"
        if alert:
            # Attribute root cause to the non-calendar feature furthest from its learned mean.
            metric_features = [f for f in self.feature_names if f not in ("hour_sin", "hour_cos", "is_weekend")]
            culprit = max(
                metric_features,
                key=lambda f: abs(x_raw[f] - self.normalizer.mean[f]) / np.sqrt(max(self.normalizer.var[f], 1e-6)),
            )

        return SANT_Plugin_Resp(
            status=plugin_base.DETECTING,
            alert=alert,
            anomaly_score=anomaly_score,
            threshold=self.locked_threshold,
            culprit=culprit
        )
