"""Small collector and transport ports used by client orchestration."""

from __future__ import annotations

from typing import Any, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from .events import MonitoringEvent


ProcessIdentity = tuple[int, float | None]
Measurements = dict[str, Any]


class SystemCollector(Protocol):
    """Discover host capabilities and hardware without platform assumptions."""

    def discover(self) -> Measurements: ...


class ResourceCollector(Protocol):
    """Read independent resource measurements at their configured intervals."""

    def sample_cpu(self) -> Measurements: ...

    def sample_memory(self) -> Measurements: ...

    def sample_disk(self) -> Measurements: ...


class NetworkCollector(Protocol):
    """Sample counters separately from the more expensive socket inventory."""

    def sample_io(self) -> Measurements: ...

    def sample_connections(self) -> Measurements: ...


class NetworkProcessCollector(Protocol):
    """Rank socket owners using an already collected connection inventory."""

    def rank(
        self, connections: Measurements, limit: int = 5,
    ) -> Measurements: ...


class ProcessCollector(Protocol):
    """Inventory process instances and associate cached socket information."""

    def snapshot(
        self, connections: list[Measurements] | None = None
    ) -> dict[ProcessIdentity, Measurements]: ...


class EventTransport(Protocol):
    """Deliver an event exposing the versioned JSON serialization interface."""

    def send(self, event: MonitoringEvent) -> None: ...

    def close(self) -> None: ...
