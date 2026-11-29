"""Unit tests for santlib.plugins.plugin_base."""

import unittest

from santlib import exceptions
from santlib.plugins import plugin_base


class TestPluginBase(unittest.TestCase):
    def test_operating_mode_to_string(self):
        self.assertEqual(plugin_base.operating_mode_to_string(plugin_base.LEARNING), "LEARNING")
        self.assertEqual(plugin_base.operating_mode_to_string(plugin_base.DETECTING), "DETECTING")
        with self.assertRaises(exceptions.InvalidArgumentError):
            plugin_base.operating_mode_to_string(99)

    def test_plugin_resp_defaults_and_serialization(self):
        resp = plugin_base.SANT_Plugin_Resp()
        self.assertEqual(resp.status, plugin_base.LEARNING)
        self.assertFalse(resp.alert)
        self.assertEqual(resp.anomaly_score, 0.0)
        self.assertEqual(resp.threshold, 0.0)
        self.assertEqual(resp.culprit, "")

        resp_dict = resp.to_dict()
        self.assertEqual(
            resp_dict,
            {
                "status": plugin_base.LEARNING,
                "alert": False,
                "anomaly_score": 0.0,
                "threshold": 0.0,
                "culprit": "",
            },
        )

    def test_sant_plugin_base_class(self):
        plugin = plugin_base.SANT_Plugin(
            name="TestPlugin",
            fields=["f1", "f2"],
            version=1.0,
        )

        self.assertEqual(plugin.get_name(), "TestPlugin")
        self.assertEqual(plugin.get_fields(), ["f1", "f2"])
        self.assertEqual(plugin.get_version(), 1.0)
        self.assertEqual(plugin.get_operating_mode(), plugin_base.LEARNING)

        plugin.set_operating_mode(plugin_base.DETECTING)
        self.assertEqual(plugin.get_operating_mode(), plugin_base.DETECTING)

        with self.assertRaises(exceptions.InvalidArgumentError):
            plugin.set_operating_mode(999)

        with self.assertRaises(NotImplementedError):
            plugin.ingest_batch({})


if __name__ == "__main__":
    unittest.main()
