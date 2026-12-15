"""Streaming statistics and normalizer using Welford's algorithm.

Provides numerically stable, single-pass computation of online sample mean
and variance without buffering historical observations, with support for
logistic sigmoid anomaly squashing over standard z-scores.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union
import numpy as np


def sigmoid(z: float, scale: float = 0.8) -> float:
    """Computes the scaled logistic sigmoid: 1 / (1 + exp(-scale * z)).

    Maps standard z-scores into the unit interval (0.0, 1.0).

    Args:
        z: Standardized z-score (val - mean) / std.
        scale: Sigmoid scaling factor (default: 0.8).

    Returns:
        Squashed float value strictly bounded in (0.0, 1.0).
    """
    return float(1.0 / (1.0 + np.exp(-scale * z)))


class WelfordNormalizer(ABC):
    """Base class for online streaming normalizers using Welford's algorithm.

    Maintains running count, mean, M2 (sum of squared deviations), and variance
    per observation in a single pass without buffering historical data.
    Computes normalized anomaly scores bounded in [0.0, 1.0] using the scaled
    logistic sigmoid function over standard z-scores.

    Attributes:
        scale: Sigmoid scaling factor applied to z-score (default: 0.8).
        eps: Small epsilon (default: 1e-6) preventing division by zero.
        initial_var: Variance assigned when count <= 1 (default: 0.0).
        count: Number of observations ingested.
    """

    def __init__(
        self,
        scale: float = 0.8,
        eps: float = 1e-6,
        initial_var: float = 0.0,
    ) -> None:
        """Initializes common Welford normalizer parameters.

        Args:
            scale: Sigmoid scaling multiplier on z-score (default: 0.8).
            eps: Epsilon floor for variance to avoid division by zero (default: 1e-6).
            initial_var: Baseline variance when count <= 1 (default: 0.0).
        """
        self.scale: float = scale
        self.eps: float = eps
        self.initial_var: float = initial_var
        self.count: int = 0

    @abstractmethod
    def update(self, val):
        """Updates running statistics with a new observation."""
        pass

    @abstractmethod
    def score(self, val):
        """Computes normalized sigmoid anomaly score(s)."""
        pass

    def __add__(self, val) -> "WelfordNormalizer":
        """Enables addition syntax: normalizer + val."""
        return self.update(val)

    def __iadd__(self, val) -> "WelfordNormalizer":
        """Enables in-place addition syntax: normalizer += val."""
        return self.update(val)


class ScalarWelfordNormalizer(WelfordNormalizer):
    """Single-stream online normalizer for scalar observations.

    Tracks a single scalar stream and computes running mean, variance, and
    sigmoid anomaly scores.

    Attributes:
        mean: Running sample mean (float).
        M2: Running sum of squared differences from the mean (float).
        var: Running population variance M2 / count (float).
    """

    def __init__(
        self,
        scale: float = 0.8,
        eps: float = 1e-6,
        initial_var: float = 0.0,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        super().__init__(scale=scale, eps=eps, initial_var=initial_var)
        self.mean: float = 0.0
        self.M2: float = 0.0
        self.var: float = self.initial_var

    def update(self, val: Union[float, int]) -> "ScalarWelfordNormalizer":
        """Updates scalar Welford statistics with a new observation.

        Args:
            val: Numeric observation.

        Returns:
            self: The updated ScalarWelfordNormalizer instance.
        """
        self.count += 1
        v = float(val)
        delta = v - self.mean
        self.mean += delta / self.count
        delta2 = v - self.mean
        self.M2 += delta * delta2
        self.var = self.M2 / self.count if self.count > 1 else self.initial_var
        return self

    def score(self, val: Union[float, int]) -> float:
        """Computes normalized sigmoid anomaly score in (0.0, 1.0).

        Args:
            val: Numeric observation to score.

        Returns:
            Float score in (0.0, 1.0).
        """
        v = float(val)
        std = np.sqrt(max(self.var, self.eps))
        z = (v - self.mean) / std
        return sigmoid(z, self.scale)

    @property
    def std(self) -> float:
        """Returns the running standard deviation."""
        return float(np.sqrt(max(self.var, self.eps)))

    def __str__(self) -> str:
        """Returns a human-readable summary of the normalizer statistics."""
        return f"ScalarWelfordNormalizer(count={self.count}, mean={self.mean:.4f}, std={self.std:.4f})"

    def __repr__(self) -> str:
        return f"ScalarWelfordNormalizer(count={self.count}, mean={self.mean}, var={self.var})"


class MultivariateWelfordNormalizer(WelfordNormalizer):
    """Multi-stream online normalizer tracking distinct named features.

    Maintains running mean, variance, and sigmoid anomaly scores per feature.

    Attributes:
        feature_names: List of tracked feature names.
        mean: Dict mapping feature names to running means.
        M2: Dict mapping feature names to running sum of squared deviations.
        var: Dict mapping feature names to running variances.
    """

    def __init__(
        self,
        feature_names: List[str],
        scale: float = 0.8,
        eps: float = 1e-6,
        initial_var: float = 0.0,
    ) -> None:
        super().__init__(scale=scale, eps=eps, initial_var=initial_var)
        self.feature_names: List[str] = list(feature_names)
        self.mean: Dict[str, float] = {f: 0.0 for f in self.feature_names}
        self.M2: Dict[str, float] = {f: 0.0 for f in self.feature_names}
        self.var: Dict[str, float] = {f: self.initial_var for f in self.feature_names}

    def update(self, val: Dict[str, float]) -> "MultivariateWelfordNormalizer":
        """Updates multivariate Welford statistics for each feature.

        Args:
            val: Dict mapping feature names to numeric values.

        Returns:
            self: The updated MultivariateWelfordNormalizer instance.
        """
        if not isinstance(val, dict):
            raise ValueError("Expected a dict of feature values for MultivariateWelfordNormalizer")

        self.count += 1
        for f in self.feature_names:
            v = float(val[f])
            delta = v - self.mean[f]
            self.mean[f] += delta / self.count
            delta2 = v - self.mean[f]
            self.M2[f] += delta * delta2
            self.var[f] = self.M2[f] / self.count if self.count > 1 else self.initial_var
        return self

    def score(
        self,
        val: Union[float, int, Dict[str, float]],
        feature: Optional[str] = None,
    ) -> Union[float, Dict[str, float]]:
        """Computes normalized sigmoid anomaly score(s) in (0.0, 1.0).

        Args:
            val: Feature dict or scalar value.
            feature: Optional feature name if scoring a scalar against a specific feature.

        Returns:
            Float score if feature is specified, or dict mapping feature names to scores.
        """
        if feature is not None:
            v = float(val)
            std = np.sqrt(max(self.var[feature], self.eps))
            z = (v - self.mean[feature]) / std
            return sigmoid(z, self.scale)

        if not isinstance(val, dict):
            raise ValueError("Scalar value passed to MultivariateWelfordNormalizer without specifying a feature name")

        out: Dict[str, float] = {}
        for f in self.feature_names:
            v = float(val[f])
            std = np.sqrt(max(self.var[f], self.eps))
            z = (v - self.mean[f]) / std
            out[f] = sigmoid(z, self.scale)
        return out

    @property
    def std(self) -> Dict[str, float]:
        """Returns running standard deviation per feature."""
        return {f: float(np.sqrt(max(v, self.eps))) for f, v in self.var.items()}

    def __repr__(self) -> str:
        return f"MultivariateWelfordNormalizer(count={self.count}, mean={self.mean}, var={self.var})"
