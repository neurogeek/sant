"""SANT Server Configuration.

This module defines the configuration dataclasses and default active instances
used by the SANT anomaly detection server, its alert notification manager,
and the registry of enabled detection plugins.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ServerConfig:
    """Configuration settings for the SANT anomaly detection server.

    Attributes:
        address: Hostname or IP address the TCP server binds to.
        port: TCP port number the server listens on for incoming telemetry batches.
        knowledge_base_dir_path: Root directory path for plugin checkpoints and allowlists.
        fail_on_invalid_batch: When True, raise an error on malformed batches instead of logging.
        fail_on_invalid_plugins: When True, raise an error on invalid plugins instead of skipping.
    """

    # Network interface address where the SANT server listens.
    address: str = "0.0.0.0"
    # TCP port number used for client telemetry ingestion.
    port: int = 8456
    # Directory path storing the server Knowledge Base and serialized plugin checkpoints.
    knowledge_base_dir_path: str = "config/KB"
    # Raise an exception instead of logging when a received telemetry batch is invalid.
    fail_on_invalid_batch: bool = False
    # Raise an exception instead of skipping when a configured plugin lacks required metadata.
    fail_on_invalid_plugins: bool = False


@dataclass
class NotificationManagerConfig:
    """Configuration settings for the alert notification manager.

    Attributes:
        alert_only: When True, only dispatch notifications for responses where alert is True.
        emails: List of recipient email addresses for alert notifications.
        batch_size: Number of queued notifications that triggers an immediate email flush.
        batch_time: Maximum seconds to wait before flushing a partially filled queue.
        smtp_host: Hostname or IP address of the outgoing SMTP server.
        smtp_port: TCP port number of the outgoing SMTP server.
        smtp_username: Optional username for SMTP authentication.
        smtp_password: Optional password for SMTP authentication.
        smtp_use_tls: When True, upgrade the SMTP connection using STARTTLS.
        sender_email: Email address placed in the From header of outgoing notifications.
    """

    # Only send notifications when a plugin response has alert=True.
    alert_only: bool = True
    # List of destination email addresses to receive alert notifications.
    emails: List[str] = field(default_factory=list)
    # Number of pending notifications to accumulate before flushing immediately.
    batch_size: int = 10
    # Maximum wait time in seconds before flushing queued alerts when batch_size is not reached.
    batch_time: int = 60
    # Hostname of the SMTP mail relay used to send alert emails.
    smtp_host: str = "localhost"
    # Port of the SMTP mail relay (commonly 587 for STARTTLS or 25 for local relay).
    smtp_port: int = 587
    # Optional SMTP account username for authenticated mail relays.
    smtp_username: Optional[str] = None
    # Optional SMTP account password for authenticated mail relays.
    smtp_password: Optional[str] = None
    # Enable STARTTLS encryption before sending credentials or email content.
    smtp_use_tls: bool = True
    # Sender address displayed in the From field of alert notification emails.
    sender_email: str = "sant-alerts@localhost"


# Active server configuration instance loaded by SANT_Server by default.
SERVER = ServerConfig()
# Active notification manager configuration instance loaded by NotificationManager.
NOTIFICATION_MANAGER = NotificationManagerConfig()

# Import enabled detector plugins after defining SERVER so plugins can read default config paths.
from santlib.plugins import compute
from santlib.plugins import process_allowlist
from santlib.plugins import os_allowlist

# Ordered list of SANT anomaly detection plugin modules registered on server startup.
SANT_PLUGINS = [
    compute,
    process_allowlist,
    os_allowlist,
]
