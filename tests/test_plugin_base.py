"""Unit tests for the SANT base plugin architecture (santlib.plugins.plugin_base).

This test suite validates the core abstractions and contracts defined in `plugin_base.py`:
1. Operating Mode Helpers:
   - Validates bidirectional mapping between integer modes (`LEARNING`, `DETECTING`)
     and human-readable string representations.
   - Ensures invalid mode inputs raise `exceptions.InvalidArgumentError`.
2. Telemetry Response Dataclass (`SANT_Plugin_Resp`):
   - Confirms good defaults for newly instantiated response objects.
   - Verifies dictionary serialization (`to_dict()`) conforming to the JSON wire protocol.
3. Base Plugin Interface (`SANT_Plugin`):
   - Verifies metadata accessors (`get_name`, `get_fields`, `get_version`).
   - Validates lifecycle mode transitions (`LEARNING` -> `DETECTING`) and rejects invalid modes.
   - Confirms abstract `ingest_batch()` raises `NotImplementedError` when called on the base class.
"""

import unittest

from santlib import exceptions
from santlib.plugins import plugin_base


class TestPluginBase(unittest.TestCase):
    """Test suite covering SANT plugin base classes, response contracts, and lifecycle modes."""

    def test_operating_mode_to_string(self):
        """Validates conversion of integer operating modes to string representations.

        Verifies that:
        - `LEARNING` maps to 'LEARNING'.
        - `DETECTING` maps to 'DETECTING'.
        - Unrecognized integer values raise `exceptions.InvalidArgumentError`.
        """
        # Verify valid operating mode conversions.
        self.assertEqual(
            plugin_base.operating_mode_to_string(plugin_base.LEARNING),
            "LEARNING",
            "LEARNING mode constant must map to string 'LEARNING'.",
        )
        self.assertEqual(
            plugin_base.operating_mode_to_string(plugin_base.DETECTING),
            "DETECTING",
            "DETECTING mode constant must map to string 'DETECTING'.",
        )

        # Verify invalid operating mode raises an InvalidArgumentError.
        with self.assertRaises(
            exceptions.InvalidArgumentError,
            msg="Unrecognized operating mode must raise InvalidArgumentError.",
        ):
            plugin_base.operating_mode_to_string(99)

    def test_plugin_resp_defaults_and_serialization(self):
        """Validates default attribute values and dictionary serialization of SANT_Plugin_Resp.

        Verifies that:
        * A default response instance starts in LEARNING mode without alerts.
        * Anomaly score and threshold default to 0.0, and culprit defaults to empty string.
        * `to_dict()` outputs the exact dictionary schema required for wire transmission.
        """
        # Initialize a default response object.
        resp = plugin_base.SANT_Plugin_Resp()

        # Check default field values.
        self.assertEqual(resp.status, plugin_base.LEARNING, "Default status should be LEARNING.")
        self.assertFalse(resp.alert, "Default response should not trigger an alert.")
        self.assertEqual(resp.anomaly_score, 0.0, "Default anomaly score should be 0.0.")
        self.assertEqual(resp.threshold, 0.0, "Default threshold should be 0.0.")
        self.assertEqual(resp.culprit, "", "Default culprit should be empty string.")

        # Verify dictionary serialization for wire transmission.
        expected_dict = {
            "status": plugin_base.LEARNING,
            "alert": False,
            "anomaly_score": 0.0,
            "threshold": 0.0,
            "culprit": "",
        }
        self.assertEqual(
            resp.to_dict(),
            expected_dict,
            "Serialized dictionary must match the expected wire protocol format.",
        )

    def test_sant_plugin_base_class(self):
        """Validates metadata accessors, lifecycle transitions, and abstract contracts of SANT_Plugin.

        Verifies that:
        * Name, fields, and version metadata are preserved and accessible via getters.
        * Initial operating mode is always LEARNING.
        * Mode transitions via `set_operating_mode()` correctly update the internal state.
        * Unsupported modes raise `exceptions.InvalidArgumentError`.
        * Calling `ingest_batch()` directly on the base class raises `NotImplementedError`.
        """
        # Instantiate the base plugin with sample metadata.
        plugin_name = "TestComputeDetector"
        required_fields = ["timestamp", "cpu", "memory"]
        plugin_version = 1.0

        plugin = plugin_base.SANT_Plugin(
            name=plugin_name,
            fields=required_fields,
            version=plugin_version,
        )

        # Validate metadata accessors.
        self.assertEqual(plugin.get_name(), plugin_name, "Plugin name getter mismatch.")
        self.assertEqual(plugin.get_fields(), required_fields, "Required fields getter mismatch.")
        self.assertEqual(plugin.get_version(), plugin_version, "Plugin version getter mismatch.")
        self.assertEqual(
            plugin.get_operating_mode(),
            plugin_base.LEARNING,
            "Initial operating mode must be LEARNING.",
        )

        # Test valid lifecycle transition to DETECTING mode.
        plugin.set_operating_mode(plugin_base.DETECTING)
        self.assertEqual(
            plugin.get_operating_mode(),
            plugin_base.DETECTING,
            "Operating mode should be updated to DETECTING.",
        )

        # Test invalid mode transition raises InvalidArgumentError.
        with self.assertRaises(
            exceptions.InvalidArgumentError,
            msg="Invalid operating mode integer must raise InvalidArgumentError.",
        ):
            plugin.set_operating_mode(999)

        # Verify abstract method enforcement on base class.
        with self.assertRaises(
            NotImplementedError,
            msg="Base class ingest_batch must raise NotImplementedError until overridden.",
        ):
            plugin.ingest_batch({})


if __name__ == "__main__":
    unittest.main()
