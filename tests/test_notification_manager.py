"""Unit tests for the SANT alert NotificationManager and SANT_Server integration."""

import io
import time
import unittest
from contextlib import redirect_stderr
from datetime import datetime, timedelta
from types import ModuleType
from unittest.mock import patch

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


class TestNotificationManager(unittest.TestCase):
    """Test suite for NotificationManager queuing, batching, SMTP dispatch, and lifecycle."""

    def _make_config(
        self,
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

    def test_alert_only_filters_non_alerts(self):
        """Verifies that alert_only=True ignores non-alerts and alert_only=False enqueues all."""
        cfg_alerts_only = self._make_config(alert_only=True, batch_size=5)
        nm = NotificationManager(cfg_alerts_only)

        nm.enqueue_alert(_make_resp(alert=False, culprit="normal"))
        self.assertEqual(len(nm.pending_alerts), 0)

        nm.enqueue_alert(_make_resp(alert=True, culprit="anomaly"))
        self.assertEqual(len(nm.pending_alerts), 1)
        self.assertEqual(nm.pending_alerts[0].culprit, "anomaly")

        # Switch to alert_only=False via reload.
        cfg_all = self._make_config(alert_only=False, batch_size=5)
        nm.reload(cfg_all)
        nm.enqueue_alert(_make_resp(alert=False, culprit="info"))
        self.assertEqual(len(nm.pending_alerts), 2)

    @patch("santlib.notification_manager.smtplib.SMTP")
    def test_batch_size_triggers_immediate_smtp_flush(self, mock_smtp_cls):
        """Verifies that reaching batch_size immediately sends an SMTP email."""
        cfg = self._make_config(
            alert_only=True,
            emails=["admin@example.com", "soc@example.com"],
            batch_size=3,
            batch_time=60,
            smtp_host="mail.example.com",
            smtp_port=587,
            smtp_username="sant-user",
            smtp_password="secret",
            smtp_use_tls=True,
            sender_email="alerts@example.com",
        )
        nm = NotificationManager(cfg)
        mock_smtp = mock_smtp_cls.return_value.__enter__.return_value

        nm.enqueue_alert(_make_resp(alert=True, culprit="proc1"))
        nm.enqueue_alert(_make_resp(alert=True, culprit="proc2"))
        self.assertEqual(len(nm.pending_alerts), 2)
        mock_smtp.send_message.assert_not_called()

        # Third alert hits batch_size and triggers SMTP dispatch.
        nm.enqueue_alert(_make_resp(alert=True, culprit="proc3"))

        self.assertEqual(len(nm.pending_alerts), 0)
        mock_smtp_cls.assert_called_once_with("mail.example.com", 587)
        mock_smtp.starttls.assert_called_once()
        mock_smtp.login.assert_called_once_with("sant-user", "secret")
        mock_smtp.send_message.assert_called_once()

        sent_msg = mock_smtp.send_message.call_args[0][0]
        self.assertEqual(sent_msg["From"], "alerts@example.com")
        self.assertEqual(sent_msg["To"], "admin@example.com, soc@example.com")
        self.assertIn("3 event(s)", sent_msg["Subject"])
        body = sent_msg.get_content()
        self.assertIn("proc1", body)
        self.assertIn("proc2", body)
        self.assertIn("proc3", body)

    @patch("santlib.notification_manager.smtplib.SMTP")
    def test_send_notifications_without_tls_or_auth(self, mock_smtp_cls):
        """Verifies that TLS and login are skipped when disabled or unset."""
        cfg = self._make_config(
            emails=["ops@example.com"],
            smtp_host="localhost",
            smtp_port=25,
            smtp_username=None,
            smtp_password=None,
            smtp_use_tls=False,
        )
        nm = NotificationManager(cfg)
        mock_smtp = mock_smtp_cls.return_value.__enter__.return_value

        nm.send_notifications([_make_resp(alert=True, culprit="disk")])

        mock_smtp_cls.assert_called_once_with("localhost", 25)
        mock_smtp.starttls.assert_not_called()
        mock_smtp.login.assert_not_called()
        mock_smtp.send_message.assert_called_once()

    @patch("santlib.notification_manager.smtplib.SMTP", side_effect=OSError("Connection refused"))
    def test_send_notifications_logs_smtp_errors(self, mock_smtp_cls):
        """Verifies that SMTP errors are logged cleanly without crashing."""
        cfg = self._make_config(emails=["ops@example.com"])
        nm = NotificationManager(cfg)

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            nm.send_notifications([_make_resp(alert=True, culprit="net")])

        self.assertIn("Failed to send alert notification email", err_buf.getvalue())
        self.assertIn("Connection refused", err_buf.getvalue())

    @patch("santlib.notification_manager.smtplib.SMTP")
    def test_batch_time_flushes_partial_batch(self, mock_smtp_cls):
        """Verifies that elapsed batch_time flushes queued alerts before reaching batch_size."""
        cfg = self._make_config(
            alert_only=True,
            emails=["oncall@example.com"],
            batch_size=10,
            batch_time=1,
        )
        nm = NotificationManager(cfg)
        mock_smtp = mock_smtp_cls.return_value.__enter__.return_value
        nm.start()
        try:
            nm.enqueue_alert(_make_resp(alert=True, culprit="delayed_alert"))
            self.assertEqual(len(nm.pending_alerts), 1)

            # Wait slightly longer than batch_time for the background thread to flush.
            time.sleep(1.3)

            self.assertEqual(len(nm.pending_alerts), 0)
            mock_smtp.send_message.assert_called_once()
            sent_msg = mock_smtp.send_message.call_args[0][0]
            self.assertEqual(sent_msg["To"], "oncall@example.com")
            self.assertIn("delayed_alert", sent_msg.get_content())
        finally:
            nm.stop()

    @patch("santlib.notification_manager.smtplib.SMTP")
    def test_start_stop_and_reload(self, mock_smtp_cls):
        """Verifies start(), stop() flushing remaining alerts, and reload() updating settings."""
        cfg = self._make_config(
            alert_only=True,
            emails=["initial@example.com"],
            batch_size=10,
            batch_time=60,
        )
        nm = NotificationManager(cfg)
        mock_smtp = mock_smtp_cls.return_value.__enter__.return_value
        self.assertFalse(nm.running)

        nm.start()
        self.assertTrue(nm.running)

        # Reload with updated configuration.
        updated_cfg = self._make_config(
            alert_only=False,
            emails=["updated@example.com"],
            batch_size=5,
            batch_time=30,
            smtp_host="smtp.updated.local",
            smtp_port=2525,
        )
        nm.reload(updated_cfg)
        self.assertFalse(nm.alert_only)
        self.assertEqual(nm.emails, ["updated@example.com"])
        self.assertEqual(nm.batch_size, 5)
        self.assertEqual(nm.batch_time, 30)
        self.assertEqual(nm.smtp_host, "smtp.updated.local")
        self.assertEqual(nm.smtp_port, 2525)

        # Enqueue one item and verify stop() flushes it via SMTP.
        nm.enqueue_alert(_make_resp(alert=True, culprit="shutdown_alert"))
        self.assertEqual(len(nm.pending_alerts), 1)

        nm.stop()

        self.assertFalse(nm.running)
        self.assertEqual(len(nm.pending_alerts), 0)
        mock_smtp_cls.assert_called_once_with("smtp.updated.local", 2525)
        mock_smtp.send_message.assert_called_once()
        sent_msg = mock_smtp.send_message.call_args[0][0]
        self.assertEqual(sent_msg["To"], "updated@example.com")

    def test_server_integration_lifecycle_and_enqueue(self):
        """Verifies SANT_Server composes, starts, enqueues to, and stops notification_manager."""
        server = SANT_Server()
        server.initialize()
        try:
            self.assertTrue(server.notification_manager.running)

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
            self.assertGreater(len(server.notification_manager.pending_alerts), 0)
            self.assertEqual(
                server.notification_manager.pending_alerts[0].culprit, "rogue_binary"
            )
        finally:
            server.stop()

        self.assertFalse(server.notification_manager.running)
        self.assertEqual(len(server.notification_manager.pending_alerts), 0)


if __name__ == "__main__":
    unittest.main()
