"""Unit tests for SANT Server plugin registration, model loading, and reloading."""

import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from types import ModuleType, SimpleNamespace

import pytest

from sant_server import SANT_Server
from santlib import exceptions
from santlib.config import server_config
from santlib.config.server_config import NotificationManagerConfig, ServerConfig
from santlib.plugins import plugin_base
from santlib.plugins.compute import ComputeAnomalyDetector
from santlib.plugins.os_allowlist import OSAllowlistDetector
from santlib.plugins.process_allowlist import ProcessAllowlistDetector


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


@pytest.fixture
def mock_batch_collection(monkeypatch):
    """Keep server integration tests independent of host data and real waits."""
    import psutil

    from santlib import telemetry

    sample_number = 0

    def snapshot(host_name=None):
        nonlocal sample_number
        timestamp = datetime(2026, 12, 14, tzinfo=timezone.utc) + timedelta(
            seconds=sample_number,
        )
        sample_number += 1
        return {
            "host": host_name or "server-test-host",
            "timestamp": timestamp.isoformat(),
            "cpu": 25.0,
            "memory": 40.0,
            "process_list": ["python", "worker"],
            "os": {"name": "Linux", "version": "6.8.0", "architecture": "x86_64"},
        }

    monkeypatch.setattr(telemetry, "collect_telemetry_snapshot", snapshot)
    monkeypatch.setattr(psutil, "cpu_percent", lambda **kwargs: 0.0)
    monkeypatch.setattr(telemetry, "time", SimpleNamespace(
        monotonic=lambda: 0.0, sleep=lambda seconds: None,
    ))


class _MockWriter:
    """Minimal asyncio StreamWriter double for testing handle_client in memory."""

    def __init__(self) -> None:
        self.data = b""

    def write(self, data: bytes) -> None:
        """Appends written bytes to the internal buffer."""
        self.data += data

    async def drain(self) -> None:
        """No-op drain coroutine."""

    def close(self) -> None:
        """No-op close method."""

    async def wait_closed(self) -> None:
        """No-op wait_closed coroutine."""


class TestSANTServer:
    """Test suite covering SANT_Server plugin validation, model loading, and reloading."""

    def test_server_initialize_loads_valid_plugins(self):
        """Verifies that SANT_Server.initialize() successfully loads all configured plugins."""
        server = SANT_Server()
        server.initialize()
        try:
            assert server.initialized is True
            assert "Compute Anomaly Detector" in server.plugins_version
            assert "Process Allowlist Detector" in server.plugins_version
            assert "OS Allowlist Detector" in server.plugins_version
            assert len(server.plugin_modules) == 3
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

        with pytest.raises(exceptions.InvalidPluginError):
            server.prepare_plugins()

    def test_server_kb_preparation(self, tmp_path):
        """Verifies that prepare_server_kb creates the knowledge base directory if missing."""
        kb_dir = os.path.join(str(tmp_path), "test_kb")
        assert not os.path.exists(kb_dir)

        server = SANT_Server(config=_make_server_config(kb_path=kb_dir))
        server.prepare_server_kb()

        assert os.path.exists(kb_dir)
        assert server.kb_path == kb_dir

    def test_server_load_existing_plugin_models_global_and_host(self, tmp_path):
        """Verifies that load_existing_plugin_models loads checkpoints into global_plugins and host_plugins."""
        temp_dir = str(tmp_path)

        # 1. Train and save checkpoint for a HOST detector.
        host_detector = ComputeAnomalyDetector(
            feature_names=["cpu", "memory"],
            host_name="worker-01",
        )
        host_detector.kb_path = temp_dir
        host_detector.set_operating_mode(plugin_base.DETECTING)
        host_detector.custom_data = "learned_weights"
        saved_host_path = host_detector.save_checkpoint()
        assert os.path.exists(saved_host_path)

        # 2. Save a GLOBAL detector checkpoint.
        dummy_allowlist = os.path.join(temp_dir, "allowlist.txt")
        with open(dummy_allowlist, "w", encoding="utf-8") as f:
            f.write("Linux|6.8.0|x86_64\n")

        global_detector = OSAllowlistDetector(allowlist_file_path=dummy_allowlist)
        global_detector.kb_path = temp_dir
        saved_global_path = global_detector.save_checkpoint()
        assert os.path.exists(saved_global_path)

        # 3. Create server and initialize to discover checkpoints from disk.
        server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
        server.initialize()
        try:
            # Verify global plugins were registered.
            assert len(server.global_plugins) == 1
            assert server.global_plugins[0].name == "OS Allowlist Detector"

            # Verify host plugins were registered for worker-01.
            assert "worker-01" in server.host_plugins
            assert len(server.host_plugins["worker-01"]) == 1
            loaded_host_plugin = server.host_plugins["worker-01"][0]
            assert loaded_host_plugin.get_operating_mode() == plugin_base.DETECTING
            assert getattr(loaded_host_plugin, "custom_data", None) == "learned_weights"

            # Verify get_plugins_for_host returns both global and host plugins.
            combined = server.get_plugins_for_host("worker-01")
            assert len(combined) == 2
        finally:
            server.stop()

    def test_server_load_existing_models_multiple_hosts(self, tmp_path):
        """Verifies that checkpoints for multiple distinct hosts are loaded into host_plugins."""
        temp_dir = str(tmp_path)
        for host_id in ["node-alpha", "node-beta"]:
            detector = ProcessAllowlistDetector(host_name=host_id)
            detector.kb_path = temp_dir
            detector.set_operating_mode(plugin_base.DETECTING)
            detector.save_checkpoint()

        server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
        server.initialize()
        try:
            assert "node-alpha" in server.host_plugins
            assert "node-beta" in server.host_plugins
            assert len(server.host_plugins["node-alpha"]) == 1
            assert len(server.host_plugins["node-beta"]) == 1
            assert server.host_plugins["node-alpha"][0].host_name == "node-alpha"
            assert server.host_plugins["node-beta"][0].host_name == "node-beta"
        finally:
            server.stop()

    def test_server_reload_plugins_same_version_preserves_models(self, tmp_path):
        """Verifies that reload_plugins reloads checkpoints when versions match."""
        temp_dir = str(tmp_path)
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
            assert "worker-02" in server.host_plugins
            assert server.host_plugins["worker-02"][0].get_operating_mode() == plugin_base.DETECTING

            # Reload plugins when versions match.
            server.reload_plugins()

            assert "worker-02" in server.host_plugins
            assert server.host_plugins["worker-02"][0].version == 1.0
            assert server.host_plugins["worker-02"][0].get_operating_mode() == plugin_base.DETECTING
        finally:
            server.stop()

    def test_server_reload_plugins_version_mismatch_warns_and_no_fallback(self, tmp_path, capsys):
        """Verifies that reload_plugins logs a warning and skips loading when versions mismatch."""
        temp_dir = str(tmp_path)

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
            assert "worker-03" in server.host_plugins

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

            # Clear prior output, trigger reload, and capture warning output.
            capsys.readouterr()
            server.reload_plugins()
            err_output = capsys.readouterr().err

            # Warning should be logged and no fallback to version 1.0 applied.
            assert "Warning" in err_output
            assert "will not be loaded (no fallback)" in err_output
            assert "worker-03" not in server.host_plugins
        finally:
            server.stop()

    def test_validate_batch_validates_list_and_length(self):
        """Verifies that validate_batch rejects non-lists and batches with fewer than 60 events."""
        server = SANT_Server()

        # Reject non-list inputs.
        with pytest.raises(exceptions.InvalidArgumentError):
            server.validate_batch("not a list")
        with pytest.raises(exceptions.InvalidArgumentError):
            server.validate_batch({"events": []})

        # Reject batches with fewer than 60 elements.
        with pytest.raises(exceptions.InvalidArgumentError):
            server.validate_batch([{"cpu": 10.0}] * 59)

        # Reject batches with non-dictionary elements.
        with pytest.raises(exceptions.InvalidArgumentError):
            server.validate_batch(["non-dict-event"] * 60)

        # Accept valid batch with at least 60 event dictionaries.
        assert server.validate_batch([{"cpu": 10.0}] * 60) is True

    def test_ingest_batch_rejects_missing_host(self):
        """Verifies that ingest_batch raises InvalidArgumentError when host cannot be determined."""
        server = SANT_Server(config=_make_server_config(fail_on_invalid_batch=True))
        server.prepare_plugins()

        # Batch without host metadata and without host argument.
        batch = [{"cpu": 10.0, "timestamp": datetime.now()} for _ in range(60)]
        with pytest.raises(exceptions.InvalidArgumentError):
            server.ingest_batch(batch)

    def test_ingest_batch_creates_host_plugins_in_learning_mode(self, tmp_path):
        """Verifies that ingest_batch instantiates host plugins in LEARNING mode when none exist."""
        temp_dir = str(tmp_path)
        server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
        server.prepare_plugins()

        # Verify no host plugins exist initially for new-host-01.
        assert "new-host-01" not in server.host_plugins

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
        assert "new-host-01" in server.host_plugins
        new_plugins = server.host_plugins["new-host-01"]
        assert len(new_plugins) > 0

        # All newly instantiated host plugins must be in LEARNING mode.
        for plugin in new_plugins:
            assert plugin.get_operating_mode() == plugin_base.LEARNING

        # No alerts should be pending since plugins are in LEARNING mode.
        assert len(server.notification_manager.pending_alerts) == 0
        assert len(responses) > 0

    def test_ingest_batch_enqueues_pending_alerts(self, tmp_path):
        """Verifies that alerts triggered by detectors are enqueued in notification_manager.pending_alerts."""
        temp_dir = str(tmp_path)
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
        assert len(server.notification_manager.pending_alerts) > 0
        triggered = [r for r in responses if r.alert]
        assert len(triggered) > 0
        assert triggered[0] in server.notification_manager.pending_alerts
        assert triggered[0].culprit == "unauthorized_malware"

    def test_client_generate_telemetry_batch(self, mock_batch_collection):
        """Verifies that generate_telemetry_batch creates a valid 60-event telemetry batch."""
        from sant_client import generate_telemetry_batch

        batch = generate_telemetry_batch(count=60)
        assert len(batch) == 60
        for event in batch:
            assert "host" in event
            assert "timestamp" in event
            assert "cpu" in event
            assert "memory" in event
            assert "process_list" in event
            assert "os" in event
            assert isinstance(event["os"], dict)
            assert "name" in event["os"]
            assert "version" in event["os"]
            assert "architecture" in event["os"]

        server = SANT_Server()
        server.initialize()
        try:
            # Verify validate_batch accepts the client generated batch.
            assert server.validate_batch(batch) is True
        finally:
            server.stop()


class TestServerAsyncClient:
    """Asynchronous end-to-end integration tests for SANT_Server request handling."""

    def test_handle_client_ingests_valid_batch(self, tmp_path, mock_batch_collection):
        """Verifies that handle_client parses and ingests a valid 60-event batch from client."""
        from sant_client import generate_telemetry_batch

        server = SANT_Server(config=_make_server_config(kb_path=str(tmp_path)))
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

            async def _run() -> str:
                reader = asyncio.StreamReader()
                reader.feed_data(request_data)
                reader.feed_eof()
                writer = _MockWriter()
                await server.handle_client(reader, writer)
                return writer.data.decode("utf-8")

            response_text = asyncio.run(_run())
            assert "200 OK" in response_text
            assert "Batch ingested successfully" in response_text
        finally:
            server.stop()

    def test_handle_client_rejects_fewer_than_60_events(self, tmp_path, mock_batch_collection):
        """Verifies that handle_client returns 400 Bad Request when batch has fewer than 60 events."""
        from sant_client import generate_telemetry_batch

        server = SANT_Server(
            config=_make_server_config(kb_path=str(tmp_path), fail_on_invalid_batch=True)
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

            async def _run() -> str:
                reader = asyncio.StreamReader()
                reader.feed_data(request_data)
                reader.feed_eof()
                writer = _MockWriter()
                await server.handle_client(reader, writer)
                return writer.data.decode("utf-8")

            response_text = asyncio.run(_run())
            assert "400 Bad Request" in response_text
            assert "at least 60 telemetry events" in response_text
        finally:
            server.stop()

    def test_handle_client_status_and_reload_endpoints(self, tmp_path):
        """Verifies GET /status reports plugin modes and POST /reload loads swapped checkpoints."""
        temp_dir = str(tmp_path)
        server = SANT_Server(config=_make_server_config(kb_path=temp_dir))
        server.initialize()
        try:
            async def _send_raw(request_bytes: bytes) -> dict:
                reader = asyncio.StreamReader()
                reader.feed_data(request_bytes)
                reader.feed_eof()
                writer = _MockWriter()
                await server.handle_client(reader, writer)
                raw = writer.data.decode("utf-8")
                assert "200 OK" in raw
                return json.loads(raw.split("\r\n\r\n", 1)[1])

            # Initial GET /status should show global OS allowlist and no host plugins.
            status_before = asyncio.run(
                _send_raw(b"GET /status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            )
            assert status_before["status"] == "ok"
            assert len(status_before["global_plugins"]) == 1
            assert status_before["host_plugins"] == {}

            # Save a pre-trained DETECTING checkpoint for demo-host in the KB directory.
            detector = ProcessAllowlistDetector(host_name="demo-host")
            detector.kb_path = temp_dir
            detector.lock_for_detection()
            detector.save_checkpoint()

            # Trigger POST /reload and verify demo-host is now loaded in DETECTING mode.
            reload_resp = asyncio.run(
                _send_raw(b"POST /reload HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n")
            )
            assert reload_resp["status"] == "ok"
            assert reload_resp["message"] == "Plugins reloaded successfully"
            assert "demo-host" in reload_resp["host_plugins"]
            assert reload_resp["host_plugins"]["demo-host"][0]["mode"] == "DETECTING"
        finally:
            server.stop()
