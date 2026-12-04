from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ServerConfig:
    """Configuration settings for the SANT anomaly detection server."""

    address: str = "127.0.0.1"
    port: int = 8456
    knowledge_base_dir_path: str = "config/KB"
    fail_on_invalid_batch: bool = False
    fail_on_invalid_plugins: bool = False


@dataclass
class NotificationManagerConfig:
    """Configuration settings for the alert notification manager."""

    alert_only: bool = True
    emails: List[str] = field(default_factory=list)
    batch_size: int = 10
    batch_time: int = 60
    smtp_host: str = "localhost"
    smtp_port: int = 587
    smtp_username: Optional[str] = None
    smtp_password: Optional[str] = None
    smtp_use_tls: bool = True
    sender_email: str = "sant-alerts@localhost"


SERVER = ServerConfig()
NOTIFICATION_MANAGER = NotificationManagerConfig()

from santlib.plugins import compute
from santlib.plugins import process_allowlist
from santlib.plugins import os_allowlist

SANT_PLUGINS = [
    compute,
    process_allowlist,
    os_allowlist
]