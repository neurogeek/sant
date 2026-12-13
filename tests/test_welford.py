"""Unit tests for santlib.welford normalizers and sigmoid function."""

import pytest

from santlib.welford import (
    MultivariateWelfordNormalizer,
    ScalarWelfordNormalizer,
    WelfordNormalizer,
    sigmoid,
)


class TestSigmoid:
    """Tests for the sigmoid activation function."""

    def test_sigmoid_values(self):
        """Verifies sigmoid output behavior across zero, positive, negative, and extreme values."""
        # z = 0 -> sigmoid = 0.5.
        assert sigmoid(0.0) == pytest.approx(0.5)

        # Positive z -> sigmoid > 0.5.
        assert sigmoid(2.0) > 0.5

        # Negative z -> sigmoid < 0.5.
        assert sigmoid(-2.0) < 0.5

        # Extreme positive z approaches 1.0.
        assert sigmoid(10.0) > 0.99

        # Extreme negative z approaches 0.0.
        assert sigmoid(-10.0) < 0.01


class TestClassHierarchy:
    """Tests for WelfordNormalizer inheritance and ABC enforcement."""

    def test_inheritance(self):
        """Verifies concrete normalizers inherit from WelfordNormalizer."""
        assert issubclass(ScalarWelfordNormalizer, WelfordNormalizer)
        assert issubclass(MultivariateWelfordNormalizer, WelfordNormalizer)

    def test_abstract_base_class(self):
        """Verifies WelfordNormalizer cannot be directly instantiated."""
        # WelfordNormalizer cannot be directly instantiated because it is an ABC.
        with pytest.raises(TypeError):
            WelfordNormalizer()


class TestScalarWelfordNormalizer:
    """Tests for ScalarWelfordNormalizer initialization, updates, scoring, and operators."""

    def test_scalar_initialization(self):
        """Verifies initial zero state of ScalarWelfordNormalizer."""
        w = ScalarWelfordNormalizer()
        assert w.count == 0
        assert w.mean == 0.0
        assert w.M2 == 0.0
        assert w.var == 0.0

    def test_scalar_welford_updates(self):
        """Verifies running count, mean, and variance calculations during updates."""
        w = ScalarWelfordNormalizer()
        w.update(10)
        assert w.count == 1
        assert w.mean == 10.0
        assert w.var == 0.0

        w.update(20)
        assert w.count == 2
        assert w.mean == 15.0
        assert w.var == 25.0

        w.update(30)
        assert w.count == 3
        assert w.mean == 20.0
        assert w.var == pytest.approx(66.6667, abs=1e-3)

    def test_scalar_score(self):
        """Verifies read-only anomaly scoring for mean and extreme values."""
        w = ScalarWelfordNormalizer()
        w.update(10)
        w.update(20)
        w.update(30)

        # Mean = 20, std ~ 8.165; z = 0 -> score = 0.5.
        score_mean = w.score(20)
        assert score_mean == pytest.approx(0.5, abs=1e-2)

        # Extreme value (100) -> score approaches 1.0 (> 0.8).
        score_high = w.score(100)
        assert score_high > 0.8

        # Score is read-only and does not mutate statistics.
        assert w.count == 3
        assert w.mean == 20.0

    def test_scalar_addition_operators(self):
        """Verifies += and + operator support on ScalarWelfordNormalizer."""
        w = ScalarWelfordNormalizer()
        w += 10
        assert w.count == 1
        assert w.mean == 10.0

        w = w + 20
        assert w.count == 2
        assert w.mean == 15.0


class TestMultivariateWelfordNormalizer:
    """Tests for MultivariateWelfordNormalizer initialization, updates, and scoring."""

    def test_multivariate_initialization(self):
        """Verifies zero-initialized per-feature statistics."""
        features = ["cpu", "ram"]
        w = MultivariateWelfordNormalizer(feature_names=features)
        assert w.count == 0
        assert w.mean == {"cpu": 0.0, "ram": 0.0}
        assert w.var == {"cpu": 0.0, "ram": 0.0}

    def test_multivariate_updates_and_scoring(self):
        """Verifies multi-feature updates and read-only scoring."""
        features = ["cpu", "ram"]
        w = MultivariateWelfordNormalizer(feature_names=features)

        w.update({"cpu": 10.0, "ram": 100.0})
        assert w.count == 1
        assert w.mean["cpu"] == 10.0
        assert w.mean["ram"] == 100.0

        w.update({"cpu": 20.0, "ram": 200.0})
        assert w.count == 2
        assert w.mean["cpu"] == 15.0
        assert w.mean["ram"] == 150.0

        w.update({"cpu": 30.0, "ram": 300.0})
        assert w.count == 3
        assert w.mean["cpu"] == 20.0
        assert w.mean["ram"] == 200.0

        scores = w.score({"cpu": 20.0, "ram": 200.0})
        assert scores["cpu"] == pytest.approx(0.5, abs=1e-2)
        assert scores["ram"] == pytest.approx(0.5, abs=1e-2)

        # Single feature scoring.
        cpu_score = w.score(20.0, feature="cpu")
        assert cpu_score == pytest.approx(0.5, abs=1e-2)

        # Score does not mutate count or mean.
        assert w.count == 3
        assert w.mean["cpu"] == 20.0
