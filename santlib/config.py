"""Validated client settings, shared by the CLI and embedded clients."""

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class ClientConfig:
    """Use seconds for intervals/timeouts and an unset server for local use."""

    cpu_interval: float = 1.0
    memory_interval: float = 1.0
    network_interval: float = 1.0
    disk_interval: float = 5.0
    process_interval: float = 5.0
    connection_interval: float = 10.0
    discovery_interval: float = 300.0
    process_query_budget_seconds: float | None = 0.1
    process_slow_recheck_interval_seconds: float = 60.0
    monitor_processes: bool = False
    monitor_connections: bool = False
    monitor_network_processes: bool = True
    network_process_limit: int = 5
    queue_size: int = 32
    cpu_threshold_percent: float = 90.0
    memory_threshold_percent: float = 90.0
    network_threshold_mbps: float | None = None
    server_host: str | None = None
    server_port: int = 8456
    connect_timeout: float = 1.0
    read_timeout: float = 1.0
    max_attempts: int = 2
    retry_backoff: float = 0.1

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Reject invalid/nonfinite settings before creating any workers."""
        positive = (
            "cpu_interval", "memory_interval", "network_interval",
            "disk_interval", "process_interval", "connection_interval",
            "discovery_interval", "connect_timeout", "read_timeout",
            "process_slow_recheck_interval_seconds",
        )
        for name in positive:
            self._number(name, getattr(self, name), positive=True)
        for name in (
            "monitor_processes", "monitor_connections",
            "monitor_network_processes",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false")
        for name in ("cpu_threshold_percent", "memory_threshold_percent"):
            self._number(name, getattr(self, name), positive=True)
            if getattr(self, name) > 100:
                raise ValueError(f"{name} must be at most 100")
        if self.network_threshold_mbps is not None:
            self._number(
                "network_threshold_mbps", self.network_threshold_mbps,
                positive=True,
            )
        if self.process_query_budget_seconds is not None:
            self._number(
                "process_query_budget_seconds",
                self.process_query_budget_seconds, positive=True,
            )
        self._number("retry_backoff", self.retry_backoff, positive=False)
        for name, maximum in (
            ("queue_size", None), ("server_port", 65535), ("max_attempts", 10),
            ("network_process_limit", 20),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            if maximum is not None and value > maximum:
                raise ValueError(f"{name} must be at most {maximum}")
        if self.server_host is not None:
            if (
                not isinstance(self.server_host, str)
                or not self.server_host.strip()
            ):
                raise ValueError("server_host must be a hostname or null")
            if (
                any(char in self.server_host for char in "/@?#")
                or any(
                    char.isspace() or ord(char) < 32
                    for char in self.server_host
                )
            ):
                raise ValueError(
                    "server_host must be a hostname without a URL "
                    "or credentials"
                )

    @staticmethod
    def _number(name: str, value: object, *, positive: bool) -> None:
        if (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or (value <= 0 if positive else value < 0)
        ):
            comparison = "greater than zero" if positive else "nonnegative"
            raise ValueError(f"{name} must be finite and {comparison}")

    @classmethod
    def from_file(cls, path: str | Path) -> "ClientConfig":
        """Read a JSON object, rejecting unknown configuration keys."""
        with Path(path).open(encoding="utf-8") as config_file:
            values = json.load(config_file)
        if not isinstance(values, dict):
            raise ValueError("Client configuration must be a JSON object")
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown client settings: {names}")
        return cls(**values)

    def to_dict(self) -> dict:
        """Return the JSON-compatible settings for configuration tooling."""
        return asdict(self)


# Re-export submodules from santlib/config/ directory if requested
try:
    import sys as _sys
    import importlib.util as _importlib_util
    import os as _os
    _server_config_path = _os.path.join(_os.path.dirname(__file__), "config", "server_config.py")
    if _os.path.exists(_server_config_path):
        _spec = _importlib_util.spec_from_file_location("santlib.config.server_config", _server_config_path)
        if _spec and _spec.loader:
            server_config = _importlib_util.module_from_spec(_spec)
            _sys.modules["santlib.config.server_config"] = server_config
            _spec.loader.exec_module(server_config)
except Exception:
    pass
