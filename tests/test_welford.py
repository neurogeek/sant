"""Unit tests for santlib.welford normalizers and sigmoid function."""

import unittest
import numpy as np

from santlib.welford import (
    sigmoid,
    WelfordNormalizer,
    ScalarWelfordNormalizer,
    MultivariateWelfordNormalizer,
)


class TestSigmoid(unittest.TestCase):
    def test_sigmoid_values(self):
        # z = 0 -> sigmoid = 0.5
        self.assertAlmostEqual(sigmoid(0.0), 0.5)

        # positive z -> sigmoid > 0.5
        self.assertGreater(sigmoid(2.0), 0.5)

        # negative z -> sigmoid < 0.5
        self.assertLess(sigmoid(-2.0), 0.5)

        # extreme positive z approaches 1.0
        self.assertGreater(sigmoid(10.0), 0.99)

        # extreme negative z approaches 0.0
        self.assertLess(sigmoid(-10.0), 0.01)


class TestClassHierarchy(unittest.TestCase):
    def test_inheritance(self):
        self.assertTrue(issubclass(ScalarWelfordNormalizer, WelfordNormalizer))
        self.assertTrue(issubclass(MultivariateWelfordNormalizer, WelfordNormalizer))

    def test_abstract_base_class(self):
        # WelfordNormalizer cannot be directly instantiated because it is an ABC
        with self.assertRaises(TypeError):
            WelfordNormalizer()


class TestScalarWelfordNormalizer(unittest.TestCase):
    def test_scalar_initialization(self):
        w = ScalarWelfordNormalizer()
        self.assertEqual(w.count, 0)
        self.assertEqual(w.mean, 0.0)
        self.assertEqual(w.M2, 0.0)
        self.assertEqual(w.var, 0.0)

    def test_scalar_welford_updates(self):
        w = ScalarWelfordNormalizer()
        w.update(10)
        self.assertEqual(w.count, 1)
        self.assertEqual(w.mean, 10.0)
        self.assertEqual(w.var, 0.0)

        w.update(20)
        self.assertEqual(w.count, 2)
        self.assertEqual(w.mean, 15.0)
        self.assertEqual(w.var, 25.0)

        w.update(30)
        self.assertEqual(w.count, 3)
        self.assertEqual(w.mean, 20.0)
        self.assertAlmostEqual(w.var, 66.6667, places=3)

    def test_scalar_score(self):
        w = ScalarWelfordNormalizer()
        w.update(10)
        w.update(20)
        w.update(30)

        # mean = 20, std ~ 8.165
        # z = 0 -> score = 0.5
        score_mean = w.score(20)
        self.assertAlmostEqual(score_mean, 0.5, places=2)

        # extreme value (100) -> score approaches 1.0 (> 0.8)
        score_high = w.score(100)
        self.assertGreater(score_high, 0.8)

        # Score is read-only: does not mutate statistics
        self.assertEqual(w.count, 3)
        self.assertEqual(w.mean, 20.0)

    def test_scalar_addition_operators(self):
        w = ScalarWelfordNormalizer()
        w += 10
        self.assertEqual(w.count, 1)
        self.assertEqual(w.mean, 10.0)

        w = w + 20
        self.assertEqual(w.count, 2)
        self.assertEqual(w.mean, 15.0)


class TestMultivariateWelfordNormalizer(unittest.TestCase):
    def test_multivariate_initialization(self):
        features = ["cpu", "ram"]
        w = MultivariateWelfordNormalizer(feature_names=features)
        self.assertEqual(w.count, 0)
        self.assertEqual(w.mean, {"cpu": 0.0, "ram": 0.0})
        self.assertEqual(w.var, {"cpu": 0.0, "ram": 0.0})

    def test_multivariate_updates_and_scoring(self):
        features = ["cpu", "ram"]
        w = MultivariateWelfordNormalizer(feature_names=features)

        w.update({"cpu": 10.0, "ram": 100.0})
        self.assertEqual(w.count, 1)
        self.assertEqual(w.mean["cpu"], 10.0)
        self.assertEqual(w.mean["ram"], 100.0)

        w.update({"cpu": 20.0, "ram": 200.0})
        self.assertEqual(w.count, 2)
        self.assertEqual(w.mean["cpu"], 15.0)
        self.assertEqual(w.mean["ram"], 150.0)

        w.update({"cpu": 30.0, "ram": 300.0})
        self.assertEqual(w.count, 3)
        self.assertEqual(w.mean["cpu"], 20.0)
        self.assertEqual(w.mean["ram"], 200.0)

        scores = w.score({"cpu": 20.0, "ram": 200.0})
        self.assertAlmostEqual(scores["cpu"], 0.5, places=2)
        self.assertAlmostEqual(scores["ram"], 0.5, places=2)

        # Single feature scoring
        cpu_score = w.score(20.0, feature="cpu")
        self.assertAlmostEqual(cpu_score, 0.5, places=2)

        # Score does not mutate count or mean
        self.assertEqual(w.count, 3)
        self.assertEqual(w.mean["cpu"], 20.0)


if __name__ == "__main__":
    unittest.main()
