"""Unit tests for SANT Server plugin registration and initialization."""

import os
import tempfile
import unittest
from types import ModuleType

from santlib import exceptions
from santlib.plugins import plugin_base
from sant_server import SANT_Server


class TestSANTServer(unittest.TestCase):
    """Test suite covering SANT_Server plugin validation and lifecycle initialization."""

    def test_server_initialize_loads_valid_plugins(self):
        """Verifies that SANT_Server.initialize() successfully loads all configured plugins."""
        server = SANT_Server()
        server.initialize()
        self.assertTrue(server.initialized)
        self.assertIn("Compute Anomaly Detector", server.plugins_version)
        self.assertIn("Process Allowlist Detector", server.plugins_version)
        self.assertIn("OS Allowlist Detector", server.plugins_version)

    def test_server_plugin_validation_rejects_missing_metadata(self):
        """Verifies that prepare_plugins raises InvalidPluginError when required metadata is missing."""
        server = SANT_Server()

        # Missing SANT_PLUGIN_TYPE
        bad_plugin = ModuleType("bad_plugin")
        bad_plugin.SANT_MODULE_NAME = "Bad Plugin"
        bad_plugin.SANT_MODULE_VERSION = 1.0
        bad_plugin.SANT_MODULE_RESPONSES = plugin_base.SINGLE_RESPONSE
        bad_plugin.SANT_CLIENT_FIELDS = ["cpu"]
        # Do not set SANT_PLUGIN_TYPE

        server.config = ModuleType("mock_config")
        server.config.SANT_PLUGINS = [bad_plugin]

        with self.assertRaises(exceptions.InvalidPluginError):
            server.prepare_plugins()

    def test_server_kb_preparation(self):
        """Verifies that prepare_server_kb creates the knowledge base directory if missing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            kb_dir = os.path.join(temp_dir, "test_kb")
            self.assertFalse(os.path.exists(kb_dir))

            server = SANT_Server()
            server.config = {"knowledge_base_dir_path": kb_dir}
            server.prepare_server_kb()

            self.assertTrue(os.path.exists(kb_dir))


if __name__ == "__main__":
    unittest.main()
