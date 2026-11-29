"""Unit tests for SANT Server plugin registration, model loading, and reloading."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from types import ModuleType

from santlib import exceptions
from santlib.plugins import compute, os_allowlist, plugin_base, process_allowlist
from santlib.plugins.compute import ComputeAnomalyDetector
from santlib.plugins.os_allowlist import OSAllowlistDetector
from santlib.plugins.process_allowlist import ProcessAllowlistDetector
from sant_server import SANT_Server


class TestSANTServer(unittest.TestCase):
    """Test suite covering SANT_Server plugin validation, model loading, and reloading."""

    def test_server_initialize_loads_valid_plugins(self):
        """Verifies that SANT_Server.initialize() successfully loads all configured plugins."""
        server = SANT_Server()
        server.initialize()
        self.assertTrue(server.initialized)
        self.assertIn("Compute Anomaly Detector", server.plugins_version)
        self.assertIn("Process Allowlist Detector", server.plugins_version)
        self.assertIn("OS Allowlist Detector", server.plugins_version)
        self.assertEqual(len(server.plugin_modules), 3)

    def test_server_plugin_validation_rejects_missing_metadata(self):
        """Verifies that prepare_plugins raises InvalidPluginError when required metadata is missing."""
        server = SANT_Server()

        # Missing SANT_PLUGIN_TYPE.
        bad_plugin = ModuleType("bad_plugin")
        bad_plugin.SANT_MODULE_NAME = "Bad Plugin"
        bad_plugin.SANT_MODULE_VERSION = 1.0
        bad_plugin.SANT_MODULE_RESPONSES = plugin_base.SINGLE_RESPONSE
        bad_plugin.SANT_CLIENT_FIELDS = ["cpu"]
        # Do not set SANT_PLUGIN_TYPE.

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
            self.assertEqual(server.kb_path, kb_dir)

    def test_server_load_existing_plugin_models_global_and_host(self):
        """Verifies that load_existing_plugin_models loads checkpoints into global_plugins and host_plugins."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # 1. Train and save checkpoint for a HOST detector.
            host_detector = ComputeAnomalyDetector(
                feature_names=["cpu", "memory"],
                host_name="worker-01",
            )
            host_detector.kb_path = temp_dir
            host_detector.set_operating_mode(plugin_base.DETECTING)
            host_detector.custom_data = "learned_weights"
            saved_host_path = host_detector.save_checkpoint()
            self.assertTrue(os.path.exists(saved_host_path))

            # 2. Save a GLOBAL detector checkpoint.
            dummy_allowlist = os.path.join(temp_dir, "allowlist.txt")
            with open(dummy_allowlist, "w") as f:
                f.write("Linux|6.8.0|x86_64\n")

            global_detector = OSAllowlistDetector(allowlist_file_path=dummy_allowlist)
            global_detector.kb_path = temp_dir
            saved_global_path = global_detector.save_checkpoint()
            self.assertTrue(os.path.exists(saved_global_path))

            # 3. Create server and initialize to discover checkpoints from disk.
            server = SANT_Server()
            server.config = {"knowledge_base_dir_path": temp_dir}
            server.initialize()

            # Verify global plugins were registered.
            self.assertEqual(len(server.global_plugins), 1)
            self.assertEqual(server.global_plugins[0].name, "OS Allowlist Detector")

            # Verify host plugins were registered for worker-01.
            self.assertIn("worker-01", server.host_plugins)
            self.assertEqual(len(server.host_plugins["worker-01"]), 1)
            loaded_host_plugin = server.host_plugins["worker-01"][0]
            self.assertEqual(loaded_host_plugin.get_operating_mode(), plugin_base.DETECTING)
            self.assertEqual(getattr(loaded_host_plugin, "custom_data", None), "learned_weights")

            # Verify get_plugins_for_host returns both global and host plugins.
            combined = server.get_plugins_for_host("worker-01")
            self.assertEqual(len(combined), 2)

    def test_server_load_existing_models_multiple_hosts(self):
        """Verifies that checkpoints for multiple distinct hosts are loaded into host_plugins."""
        with tempfile.TemporaryDirectory() as temp_dir:
            for host_id in ["node-alpha", "node-beta"]:
                detector = ProcessAllowlistDetector(host_name=host_id)
                detector.kb_path = temp_dir
                detector.set_operating_mode(plugin_base.DETECTING)
                detector.save_checkpoint()

            server = SANT_Server()
            server.config = {"knowledge_base_dir_path": temp_dir}
            server.initialize()

            self.assertIn("node-alpha", server.host_plugins)
            self.assertIn("node-beta", server.host_plugins)
            self.assertEqual(len(server.host_plugins["node-alpha"]), 1)
            self.assertEqual(len(server.host_plugins["node-beta"]), 1)
            self.assertEqual(server.host_plugins["node-alpha"][0].host_name, "node-alpha")
            self.assertEqual(server.host_plugins["node-beta"][0].host_name, "node-beta")

    def test_server_reload_plugins_same_version_preserves_models(self):
        """Verifies that reload_plugins reloads checkpoints when versions match."""
        with tempfile.TemporaryDirectory() as temp_dir:
            detector = ComputeAnomalyDetector(
                feature_names=["cpu", "memory"],
                host_name="worker-02",
            )
            detector.kb_path = temp_dir
            detector.version = 1.0
            detector.set_operating_mode(plugin_base.DETECTING)
            detector.save_checkpoint()

            server = SANT_Server()
            server.config = {"knowledge_base_dir_path": temp_dir}
            server.initialize()

            self.assertIn("worker-02", server.host_plugins)
            self.assertEqual(server.host_plugins["worker-02"][0].get_operating_mode(), plugin_base.DETECTING)

            # Reload plugins when versions match.
            server.reload_plugins()

            self.assertIn("worker-02", server.host_plugins)
            self.assertEqual(server.host_plugins["worker-02"][0].version, 1.0)
            self.assertEqual(server.host_plugins["worker-02"][0].get_operating_mode(), plugin_base.DETECTING)

    def test_server_reload_plugins_version_mismatch_warns_and_no_fallback(self):
        """Verifies that reload_plugins prints a warning and skips loading when versions mismatch."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save detector checkpoint at old version 1.0 in DETECTING mode.
            detector = ComputeAnomalyDetector(
                feature_names=["cpu", "memory"],
                host_name="worker-03",
            )
            detector.kb_path = temp_dir
            detector.version = 1.0
            detector.set_operating_mode(plugin_base.DETECTING)
            detector.save_checkpoint()

            server = SANT_Server()
            server.config = {"knowledge_base_dir_path": temp_dir}
            server.initialize()

            # Initially loaded version 1.0.
            self.assertIn("worker-03", server.host_plugins)

            # Simulate updated plugin configuration with version 2.0.
            mock_compute = ModuleType("compute")
            mock_compute.SANT_MODULE_NAME = "Compute Anomaly Detector"
            mock_compute.SANT_MODULE_VERSION = 2.0
            mock_compute.SANT_MODULE_RESPONSES = plugin_base.SINGLE_RESPONSE
            mock_compute.SANT_CLIENT_FIELDS = ["cpu", "memory"]
            mock_compute.SANT_PLUGIN_TYPE = plugin_base.HOST

            mock_config = ModuleType("mock_config")
            mock_config.knowledge_base_dir_path = temp_dir
            mock_config.SANT_PLUGINS = [mock_compute]
            server.config = mock_config

            # Trigger reload plugins and capture warning output.
            buf = io.StringIO()
            with redirect_stdout(buf):
                server.reload_plugins()

            # Warning should be printed and no fallback to version 1.0 applied.
            output = buf.getvalue()
            self.assertIn("Warning", output)
            self.assertIn("will not be loaded (no fallback)", output)
            self.assertNotIn("worker-03", server.host_plugins)


if __name__ == "__main__":
    unittest.main()
