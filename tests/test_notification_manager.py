"""Unit tests for the SANT alert NotificationManager and SANT_Server integration."""

from datetime import datetime, timedelta
import time
from types import ModuleType

from sant_server import SANT_Server
from santlib.config.server_config import NotificationManagerConfig
from santlib.notification_manager import NotificationManager
from santlib.plugins import plugin_base
from santlib.plugins.process_allowlist import ProcessAllowlistDetector


def _make_resp(alert: bool = True, culprit: str = "cpu") -> plugin_base.SANT_Plugin_Resp:
    """Helper to build a sample SANT_Plugin_Resp."""
    return plugin_base.SANT_Plugin_Resp(
        status=plugin_base.DETECTING,
        alert=alert,
        anomaly_score=1.0 if alert else 0.1,
        threshold=0.5,
        culprit=culprit,
    )


def _make_config(
    alert_only: bool = True,
    emails=None,
    batch_size: int = 10,
    batch_time: int = 60,
    smtp_host: str = "smtp.example.com",
    smtp_port: int = 587,
    smtp_username=None,
    smtp_password=None,
    smtp_use_tls: bool = True,
    sender_email: str = "sant-alerts@example.com",
) -> ModuleType:
    """Builds a mock server configuration module with NotificationManagerConfig."""
    cfg = ModuleType("mock_server_config")
    cfg.NOTIFICATION_MANAGER = NotificationManagerConfig(
        alert_only=alert_only,
        emails=emails if emails is not None else ["secops@example.com"],
        batch_size=batch_size,
        batch_time=batch_time,
        smtp_host=smtp_host,
        smtp_port=smtp_port,
        smtp_username=smtp_username,
        smtp_password=smtp_password,
        smtp_use_tls=smtp_use_tls,
        sender_email=sender_email,
    )
    return cfg


class TestNotificationManager:
    """Test suite for NotificationManager queuing, batching, simulated email dispatch, and lifecycle."""

    def test_alert_only_filters_non_alerts(self):
        """Verifies that alert_only=True ignores non-alerts and alert_only=False enqueues all."""
        cfg_alerts_only = _make_config(alert_only=True, batch_size=5)
        nm = NotificationManager(cfg_alerts_only)

        nm.enqueue_alert(_make_resp(alert=False, culprit="normal"))
        assert len(nm.pending_alerts) == 0

        nm.enqueue_alert(_make_resp(alert=True, culprit="anomaly"))
        assert len(nm.pending_alerts) == 1
        assert nm.pending_alerts[0].culprit == "anomaly"

        # Switch to alert_only=False via reload.
        cfg_all = _make_config(alert_only=False, batch_size=5)
        nm.reload(cfg_all)
        nm.enqueue_alert(_make_resp(alert=False, culprit="info"))
        assert len(nm.pending_alerts) == 2

    def test_batch_size_triggers_immediate_flush(self, capsys):
        """Verifies that reaching batch_size immediately prints the simulated email."""
        cfg = _make_config(
            alert_only=True,
            emails=["admin@example.com", "soc@example.com"],
            batch_size=3,
            batch_time=60,
            sender_email="alerts@example.com",
        )
        nm = NotificationManager(cfg)

        nm.enqueue_alert(_make_resp(alert=True, culprit="proc1"))
        nm.enqueue_alert(_make_resp(alert=True, culprit="proc2"))
        assert len(nm.pending_alerts) == 2
        assert capsys.readouterr().out == ""

        # Third alert hits batch_size and triggers simulated email dispatch.
        nm.enqueue_alert(_make_resp(alert=True, culprit="proc3"))

        assert len(nm.pending_alerts) == 0
        output = capsys.readouterr().out
        assert "Simulated Alert Notification Email" in output
        assert "From:    alerts@example.com" in output
        assert "To:      admin@example.com, soc@example.com" in output
        assert "3 event(s)" in output
        assert "proc1" in output
        assert "proc2" in output
        assert "proc3" in output

    def test_send_notifications_skips_when_no_emails(self, capsys):
        """Verifies that missing recipient emails logs an error and skips dispatch."""
        cfg = _make_config(emails=[])
        nm = NotificationManager(cfg)

        nm.send_notifications([_make_resp(alert=True, culprit="disk")])

        captured = capsys.readouterr()
        assert captured.out == ""
        assert "No notification emails configured" in captured.err

    def test_batch_time_flushes_partial_batch(self, capsys):
        """Verifies that elapsed batch_time flushes queued alerts before reaching batch_size."""
        cfg = _make_config(
            alert_only=True,
            emails=["oncall@example.com"],
            batch_size=10,
            batch_time=1,
        )
        nm = NotificationManager(cfg)
        nm.start()
        try:
            nm.enqueue_alert(_make_resp(alert=True, culprit="delayed_alert"))
            assert len(nm.pending_alerts) == 1

            # Wait slightly longer than batch_time for the background thread to flush.
            time.sleep(1.3)

            assert len(nm.pending_alerts) == 0
            output = capsys.readouterr().out
            assert "To:      oncall@example.com" in output
            assert "delayed_alert" in output
        finally:
            nm.stop()

    def test_start_stop_and_reload(self, capsys):
        """Verifies start(), stop() flushing remaining alerts, and reload() updating settings."""
        cfg = _make_config(
            alert_only=True,
            emails=["initial@example.com"],
            batch_size=10,
            batch_time=60,
        )
        nm = NotificationManager(cfg)
        assert nm.running is False

        nm.start()
        assert nm.running is True

        # Reload with updated configuration.
        updated_cfg = _make_config(
            alert_only=False,
            emails=["updated@example.com"],
            batch_size=5,
            batch_time=30,
            smtp_host="smtp.updated.local",
            smtp_port=2525,
        )
        nm.reload(updated_cfg)
        assert nm.alert_only is False
        assert nm.emails == ["updated@example.com"]
        assert nm.batch_size == 5
        assert nm.batch_time == 30
        assert nm.smtp_host == "smtp.updated.local"
        assert nm.smtp_port == 2525

        # Enqueue one item and verify stop() flushes and prints the simulated email.
        nm.enqueue_alert(_make_resp(alert=True, culprit="shutdown_alert"))
        assert len(nm.pending_alerts) == 1

        nm.stop()

        assert nm.running is False
        assert len(nm.pending_alerts) == 0
        output = capsys.readouterr().out
        assert "To:      updated@example.com" in output
        assert "shutdown_alert" in output

    def test_server_integration_lifecycle_and_enqueue(self):
        """Verifies SANT_Server composes, starts, enqueues to, and stops notification_manager."""
        server = SANT_Server()
        server.initialize()
        try:
            assert server.notification_manager.running is True

            # Configure a detecting plugin to produce an alert for a test host.
            detector = ProcessAllowlistDetector(host_name="notify-host")
            detector.set_operating_mode(plugin_base.DETECTING)
            server.host_plugins["notify-host"] = [detector]

            # Prevent immediate flush by keeping batch_size large during assertion.
            server.notification_manager.batch_size = 1000
            server.notification_manager.pending_alerts.clear()

            now = datetime(2026, 12, 3, 21, 0, 0)
            batch = [
                {
                    "host": "notify-host",
                    "timestamp": now + timedelta(seconds=i),
                    "cpu": 10.0,
                    "memory": 20.0,
                    "process_list": ["rogue_binary"],
                    "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"},
                }
                for i in range(60)
            ]

            server.ingest_batch(batch, host="notify-host")
            assert len(server.notification_manager.pending_alerts) > 0
            assert server.notification_manager.pending_alerts[0].culprit == "rogue_binary"
        finally:
            server.stop()

        assert server.notification_manager.running is False
        assert len(server.notification_manager.pending_alerts) == 0
