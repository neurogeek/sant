"""Unit tests for SANT Server plugin registration, model loading, and reloading."""

import asyncio
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from datetime import datetime, timedelta
from types import ModuleType

from santlib import exceptions
from santlib.config import server_config
from santlib.config.server_config import NotificationManagerConfig, ServerConfig
from santlib.plugins import plugin_base
from santlib.plugins.compute import ComputeAnomalyDetector
from santlib.plugins.os_allowlist import OSAllowlistDetector
from santlib.plugins.process_allowlist import ProcessAllowlistDetector
from sant_server import SANT_Server


def _make_server_config(
    kb_path: str = "config/KB",
    fail_on_invalid_batch: bool = False,
    fail_on_invalid_plugins: bool = False,
    plugins=None,
) -> ModuleType:
    """Creates a mock server configuration module backed by ServerConfig."""
    cfg = ModuleType("mock_server_config")
    cfg.SERVER = ServerConfig(
        knowledge_base_dir_path=kb_path,
        fail_on_invalid_batch=fail_on_invalid_batch,
        fail_on_invalid_plugins=fail_on_invalid_plugins,
    )
    cfg.NOTIFICATION_MANAGER = NotificationManagerConfig()
    cfg.SANT_PLUGINS = plugins if plugins is not None else list(server_config.SANT_PLUGINS)
    return cfg


class TestSANTServer(unittest.TestCase):
    """Test suite covering SANT_Server plugin validation, model loading, and reloading."""

    def test_server_initialize_loads_valid_plugins(self):
        """Verifies that SANT_Server.initialize() successfully loads all configured plugins."""
        server = SANT_Server()
        server.initialize()
        try:
            self.assertTrue(server.initialized)
            self.assertIn("Compute Anomaly Detector", server.plugins_version)
            self.assertIn("Process Allowlist Detector", server.plugins_version)
            self.assertIn("OS Allowlist Detector", server.plugins_version)
            self.assertEqual(len(server.plugin_modules), 3)
        finally:
            server.stop()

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

        server.config = _make_server_config(
            fail_on_invalid_plugins=True,
            plugins=[bad_plugin],
        )

        with self.assertRaises(exceptions.InvalidPluginError):
            server.prepare_plugins()

    def test_server_kb_preparation(self):
        """Verifies that prepare_server_kb creates the knowledge base directory if missing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            kb_dir = os.path.join(temp_dir, "test_kb")
            self.assertFalse(os.path.exists(kb_dir))

            server = SANT_Server(config=_make_server_config(kb_path=kb_dir))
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
            server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
            server.initialize()
            try:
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
            finally:
                server.stop()

    def test_server_load_existing_models_multiple_hosts(self):
        """Verifies that checkpoints for multiple distinct hosts are loaded into host_plugins."""
        with tempfile.TemporaryDirectory() as temp_dir:
            for host_id in ["node-alpha", "node-beta"]:
                detector = ProcessAllowlistDetector(host_name=host_id)
                detector.kb_path = temp_dir
                detector.set_operating_mode(plugin_base.DETECTING)
                detector.save_checkpoint()

            server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
            server.initialize()
            try:
                self.assertIn("node-alpha", server.host_plugins)
                self.assertIn("node-beta", server.host_plugins)
                self.assertEqual(len(server.host_plugins["node-alpha"]), 1)
                self.assertEqual(len(server.host_plugins["node-beta"]), 1)
                self.assertEqual(server.host_plugins["node-alpha"][0].host_name, "node-alpha")
                self.assertEqual(server.host_plugins["node-beta"][0].host_name, "node-beta")
            finally:
                server.stop()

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

            server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
            server.initialize()
            try:
                self.assertIn("worker-02", server.host_plugins)
                self.assertEqual(server.host_plugins["worker-02"][0].get_operating_mode(), plugin_base.DETECTING)

                # Reload plugins when versions match.
                server.reload_plugins()

                self.assertIn("worker-02", server.host_plugins)
                self.assertEqual(server.host_plugins["worker-02"][0].version, 1.0)
                self.assertEqual(server.host_plugins["worker-02"][0].get_operating_mode(), plugin_base.DETECTING)
            finally:
                server.stop()

    def test_server_reload_plugins_version_mismatch_warns_and_no_fallback(self):
        """Verifies that reload_plugins logs a warning and skips loading when versions mismatch."""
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

            server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
            server.initialize()
            try:
                # Initially loaded version 1.0.
                self.assertIn("worker-03", server.host_plugins)

                # Simulate updated plugin configuration with version 2.0.
                mock_compute = ModuleType("compute")
                mock_compute.SANT_MODULE_NAME = "Compute Anomaly Detector"
                mock_compute.SANT_MODULE_VERSION = 2.0
                mock_compute.SANT_MODULE_RESPONSES = plugin_base.SINGLE_RESPONSE
                mock_compute.SANT_CLIENT_FIELDS = ["cpu", "memory"]
                mock_compute.SANT_PLUGIN_TYPE = plugin_base.HOST

                server.config = _make_server_config(
                    kb_path=temp_dir,
                    plugins=[mock_compute],
                )

                # Trigger reload plugins and capture warning output.
                buf = io.StringIO()
                with redirect_stderr(buf):
                    server.reload_plugins()

                # Warning should be logged and no fallback to version 1.0 applied.
                output = buf.getvalue()
                self.assertIn("Warning", output)
                self.assertIn("will not be loaded (no fallback)", output)
                self.assertNotIn("worker-03", server.host_plugins)
            finally:
                server.stop()

    def test_validate_batch_validates_list_and_length(self):
        """Verifies that validate_batch rejects non-lists and batches with fewer than 60 events."""
        server = SANT_Server()

        # Reject non-list inputs.
        with self.assertRaises(exceptions.InvalidArgumentError):
            server.validate_batch("not a list")
        with self.assertRaises(exceptions.InvalidArgumentError):
            server.validate_batch({"events": []})

        # Reject batches with fewer than 60 elements.
        with self.assertRaises(exceptions.InvalidArgumentError):
            server.validate_batch([{"cpu": 10.0}] * 59)

        # Reject batches with non-dictionary elements.
        with self.assertRaises(exceptions.InvalidArgumentError):
            server.validate_batch(["non-dict-event"] * 60)

        # Accept valid batch with at least 60 event dictionaries.
        self.assertTrue(server.validate_batch([{"cpu": 10.0}] * 60))

    def test_ingest_batch_rejects_missing_host(self):
        """Verifies that ingest_batch raises InvalidArgumentError when host cannot be determined."""
        server = SANT_Server(config=_make_server_config(fail_on_invalid_batch=True))
        server.prepare_plugins()

        # Batch without host metadata and without host argument.
        batch = [{"cpu": 10.0, "timestamp": datetime.now()} for _ in range(60)]
        with self.assertRaises(exceptions.InvalidArgumentError):
            server.ingest_batch(batch)

    def test_ingest_batch_creates_host_plugins_in_learning_mode(self):
        """Verifies that ingest_batch instantiates host plugins in LEARNING mode when none exist."""
        with tempfile.TemporaryDirectory() as temp_dir:
            server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
            server.prepare_plugins()

            # Verify no host plugins exist initially for new-host-01.
            self.assertNotIn("new-host-01", server.host_plugins)

            # Construct 60 telemetry event snapshots.
            now = datetime(2026, 11, 29, 14, 0, 0)
            batch = [
                {
                    "host": "new-host-01",
                    "timestamp": now + timedelta(seconds=i),
                    "cpu": 15.0,
                    "memory": 30.0,
                    "process_list": ["sshd", "python"],
                    "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"},
                }
                for i in range(60)
            ]

            responses = server.ingest_batch(batch)

            # Host plugins must be created for new-host-01.
            self.assertIn("new-host-01", server.host_plugins)
            new_plugins = server.host_plugins["new-host-01"]
            self.assertGreater(len(new_plugins), 0)

            # All newly instantiated host plugins must be in LEARNING mode.
            for plugin in new_plugins:
                self.assertEqual(plugin.get_operating_mode(), plugin_base.LEARNING)

            # No alerts should be pending since plugins are in LEARNING mode.
            self.assertEqual(len(server.notification_manager.pending_alerts), 0)
            self.assertGreater(len(responses), 0)

    def test_ingest_batch_enqueues_pending_alerts(self):
        """Verifies that alerts triggered by detectors are enqueued in notification_manager.pending_alerts."""
        with tempfile.TemporaryDirectory() as temp_dir:
            server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
            server.prepare_plugins()
            server.notification_manager.batch_size = 1000

            # Set up a ProcessAllowlistDetector in DETECTING mode for target host.
            detector = ProcessAllowlistDetector(host_name="alert-host")
            detector.kb_path = temp_dir
            detector.set_operating_mode(plugin_base.DETECTING)
            server.host_plugins["alert-host"] = [detector]

            # Ingest batch containing an unknown process never seen during learning.
            now = datetime(2026, 11, 29, 15, 0, 0)
            batch = [
                {
                    "host": "alert-host",
                    "timestamp": now + timedelta(seconds=i),
                    "cpu": 10.0,
                    "memory": 20.0,
                    "process_list": ["unauthorized_malware"],
                    "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"},
                }
                for i in range(60)
            ]

            responses = server.ingest_batch(batch, host="alert-host")

            # Verify that alert was triggered and appended to pending_alerts queue.
            self.assertGreater(len(server.notification_manager.pending_alerts), 0)
            triggered = [r for r in responses if r.alert]
            self.assertGreater(len(triggered), 0)
            self.assertIn(triggered[0], server.notification_manager.pending_alerts)
            self.assertEqual(triggered[0].culprit, "unauthorized_malware")

    def test_client_generate_telemetry_batch(self):
        """Verifies that generate_telemetry_batch creates a valid 60-event telemetry batch."""
        from sant_client import generate_telemetry_batch

        batch = generate_telemetry_batch(count=60)
        self.assertEqual(len(batch), 60)
        for event in batch:
            self.assertIn("host", event)
            self.assertIn("timestamp", event)
            self.assertIn("cpu", event)
            self.assertIn("memory", event)
            self.assertIn("process_list", event)
            self.assertIn("os", event)
            self.assertIsInstance(event["os"], dict)
            self.assertIn("name", event["os"])
            self.assertIn("version", event["os"])
            self.assertIn("architecture", event["os"])

        server = SANT_Server()
        server.initialize()
        try:
            # Verify validate_batch accepts the client generated batch.
            self.assertTrue(server.validate_batch(batch))
        finally:
            server.stop()


class TestServerAsyncClient(unittest.IsolatedAsyncioTestCase):
    """Asynchronous end-to-end integration tests for SANT_Server request handling."""

    async def test_handle_client_ingests_valid_batch(self):
        """Verifies that handle_client parses and ingests a valid 60-event batch from client."""
        from sant_client import generate_telemetry_batch

        with tempfile.TemporaryDirectory() as temp_dir:
            server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
            server.initialize()
            try:
                batch = generate_telemetry_batch(count=60)
                body = json.dumps(batch).encode("utf-8")
                request_data = (
                    b"POST /events HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("utf-8")
                    + body
                )

                reader = asyncio.StreamReader()
                reader.feed_data(request_data)
                reader.feed_eof()

                class MockWriter:
                    def __init__(self):
                        self.data = b""

                    def write(self, data):
                        self.data += data

                    async def drain(self):
                        pass

                    def close(self):
                        pass

                    async def wait_closed(self):
                        pass

                writer = MockWriter()
                await server.handle_client(reader, writer)

                response_text = writer.data.decode("utf-8")
                self.assertIn("200 OK", response_text)
                self.assertIn("Batch ingested successfully", response_text)
            finally:
                server.stop()

    async def test_handle_client_rejects_fewer_than_60_events(self):
        """Verifies that handle_client returns 400 Bad Request when batch has fewer than 60 events."""
        from sant_client import generate_telemetry_batch

        with tempfile.TemporaryDirectory() as temp_dir:
            server = SANT_Server(
                config=_make_server_config(kb_path=temp_dir, fail_on_invalid_batch=True)
            )
            server.initialize()
            try:
                batch = generate_telemetry_batch(count=10)
                body = json.dumps(batch).encode("utf-8")
                request_data = (
                    b"POST /events HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("utf-8")
                    + body
                )

                reader = asyncio.StreamReader()
                reader.feed_data(request_data)
                reader.feed_eof()

                class MockWriter:
                    def __init__(self):
                        self.data = b""

                    def write(self, data):
                        self.data += data

                    async def drain(self):
                        pass

                    def close(self):
                        pass

                    async def wait_closed(self):
                        pass

                writer = MockWriter()
                await server.handle_client(reader, writer)

                response_text = writer.data.decode("utf-8")
                self.assertIn("400 Bad Request", response_text)
                self.assertIn("at least 60 telemetry events", response_text)
            finally:
                server.stop()


if __name__ == "__main__":
    unittest.main()
