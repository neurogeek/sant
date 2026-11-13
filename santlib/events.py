"""Legacy login statistics and versioned, JSON-compatible monitoring events."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from typing import Any, ClassVar


def utc_timestamp() -> str:
    """Return a UTC ISO 8601 timestamp with an explicit ``Z`` suffix."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def validate_json_data(value: Any) -> None:
    """Reject non-JSON values, nonfinite numbers, and credential fields."""
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("Event object keys must be strings")
            normalized = "".join(
                char.lower() for char in key if char.isalnum()
            )
            if normalized in {
                "password", "passwd", "token", "accesstoken", "refreshtoken",
                "authtoken", "bearertoken", "apitoken", "sessiontoken",
                "authorization", "secret", "clientsecret", "apikey",
                "privatekey", "cookie", "sessioncookie", "credentials",
            }:
                raise ValueError(
                    "Credential fields are not permitted in events"
                )
            validate_json_data(child)
    elif isinstance(value, list):
        for child in value:
            validate_json_data(child)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Event numbers must be finite")
    elif value is not None and not isinstance(value, (str, int, bool)):
        raise ValueError(
            f"Unsupported event value type: {type(value).__name__}"
        )


class Serializable:
    """Preserve the original login-statistics serialization interface."""

    def __init__(self) -> None:
        self.__stats: dict[str, Any] = {}

    def set_stats(self, new_value: dict[str, Any]) -> None:
        self.__stats = new_value

    def get_stats(self) -> dict[str, Any]:
        return self.__stats

    def serialize(self) -> str:
        return json.dumps(self.__stats, allow_nan=False)

    def unserialize(self, serialized: str | None = None) -> dict[str, Any]:
        """Decode supplied JSON, or return a JSON copy of the current stats."""
        return json.loads(
            self.serialize() if serialized is None else serialized
        )


class LoginEvent(Serializable):
    """Retain the historical login model and local-hour aggregation."""

    def __init__(
        self, login: str, event_time: float, was_successful: bool
    ) -> None:
        super().__init__()
        self.login = login
        self.event_time = event_time
        self.was_successful = was_successful
        self.event_datetime = datetime.fromtimestamp(event_time)
        self.set_stats({
            "event_time": self.event_time,
            "event_weekday": self.event_datetime.weekday(),
            "event_hour_of_day": self.event_datetime.hour,
            "event_success": was_successful,
        })


@dataclass(slots=True)
class MonitoringEvent:
    """Version 1.0 event envelope; all measurements belong in ``data``.

    ``units`` maps measurement names to explicit units such as bytes, percent,
    seconds, Hz, or Mbps. Telemetry is distinguished from notable state changes
    by ``kind``. Supplied timestamps are normalized to UTC.
    """

    host_id: str
    source: str
    data: dict[str, Any]
    units: dict[str, str] | None = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_timestamp)
    kind: str | None = None

    schema_version: ClassVar[str] = "1.0"
    event_type: ClassVar[str] = "monitoring_event"
    default_kind: ClassVar[str] = "event"

    def __post_init__(self) -> None:
        if not isinstance(self.host_id, str) or not self.host_id:
            raise ValueError("host_id must be a nonempty string")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a nonempty string")
        if self.units is None:
            self.units = {}
        if not isinstance(self.data, dict) or not isinstance(self.units, dict):
            raise ValueError("data and units must be objects")
        if not all(isinstance(unit, str) for unit in self.units.values()):
            raise ValueError("Measurement units must be strings")
        self.kind = self.default_kind if self.kind is None else self.kind
        if self.kind not in {"telemetry", "event"}:
            raise ValueError("kind must be telemetry or event")
        if self.timestamp is None:
            self.timestamp = utc_timestamp()
        try:
            parsed = datetime.fromisoformat(
                self.timestamp.replace("Z", "+00:00")
            )
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("timestamp must be an ISO 8601 string") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("timestamp must include a timezone")
        self.timestamp = parsed.astimezone(timezone.utc).isoformat().replace(
            "+00:00", "Z"
        )
        validate_json_data(self.data)
        validate_json_data(self.units)
        self.data = deepcopy(self.data)
        self.units = deepcopy(self.units)

    def _envelope(self) -> dict[str, Any]:
        """Build an envelope without duplicating the measurement payload."""
        payload = {
            "schema_version": self.schema_version,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "host_id": self.host_id,
            "source": self.source,
            "kind": self.kind,
            "data": self.data,
            "units": self.units,
        }
        validate_json_data(payload)
        return payload

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON-compatible envelope."""
        return deepcopy(self._envelope())

    def serialize(self) -> str:
        """Serialize as strict JSON, without NaN or Infinity extensions."""
        return json.dumps(
            self._envelope(), allow_nan=False, separators=(",", ":")
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MonitoringEvent:
        """Validate and reconstruct a known event from a versioned envelope."""
        if not isinstance(payload, dict):
            raise ValueError("Event envelope must be an object")
        if payload.get("schema_version") != cls.schema_version:
            raise ValueError("Unsupported event schema version")
        event_type = payload.get("event_type")
        if not isinstance(event_type, str):
            raise ValueError("event_type must be a string")
        event_class = _EVENT_TYPES.get(event_type)
        if event_class is None:
            raise ValueError("Unknown monitoring event type")
        required = {"timestamp", "host_id", "source", "kind", "data", "units"}
        if not required.issubset(payload):
            raise ValueError("Incomplete event envelope")
        return event_class(**{key: payload[key] for key in required})

    @classmethod
    def deserialize(cls, serialized: str) -> MonitoringEvent:
        """Decode strict JSON and reconstruct its concrete monitoring event."""
        try:
            payload = json.loads(serialized)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("Invalid event JSON") from exc
        return cls.from_dict(payload)


class SystemStartupEvent(MonitoringEvent):
    """Initial host discovery and capability snapshot."""

    __slots__ = ()
    event_type = "system_startup"


class SystemHealthEvent(MonitoringEvent):
    """Periodic resource measurements, including monitoring overhead."""

    __slots__ = ()
    event_type = "system_health"
    default_kind = "telemetry"


class NetworkActivityEvent(MonitoringEvent):
    """Periodic cumulative network counters, rates, or connection inventory."""

    __slots__ = ()
    event_type = "network_activity"
    default_kind = "telemetry"


class NetworkInterfaceChangeEvent(MonitoringEvent):
    """A discovered interface was added, removed, or changed."""

    __slots__ = ()
    event_type = "network_interface_change"


class ProcessStartedEvent(MonitoringEvent):
    """A new PID and process creation-time pair was observed."""

    __slots__ = ()
    event_type = "process_started"


class ProcessStoppedEvent(MonitoringEvent):
    """A previously observed process instance is no longer running."""

    __slots__ = ()
    event_type = "process_stopped"


class ResourceThresholdEvent(MonitoringEvent):
    """A configured resource threshold was crossed or recovered."""

    __slots__ = ()
    event_type = "resource_threshold"


_EVENT_TYPES = {
    event_class.event_type: event_class
    for event_class in (
        MonitoringEvent, SystemStartupEvent, SystemHealthEvent,
        NetworkActivityEvent, NetworkInterfaceChangeEvent, ProcessStartedEvent,
        ProcessStoppedEvent, ResourceThresholdEvent,
    )
}


