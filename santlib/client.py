"""Client lifecycle, scheduled collection, change detection and delivery."""

import logging
import math
import queue
import threading
import time
from enum import Enum
from typing import Callable

from .collectors import (
    PsutilNetworkCollector,
    PsutilNetworkProcessCollector,
    PsutilProcessCollector,
    PsutilResourceCollector,
    PsutilSystemCollector,
)
from .config import ClientConfig
from .events import (
    MonitoringEvent,
    NetworkActivityEvent,
    NetworkInterfaceChangeEvent,
    ProcessStartedEvent,
    ProcessStoppedEvent,
    ResourceThresholdEvent,
    SystemHealthEvent,
    SystemStartupEvent,
)
from .ports import (
    EventTransport,
    NetworkCollector,
    NetworkProcessCollector,
    ProcessCollector,
    ResourceCollector,
    SystemCollector,
)

LOGGER = logging.getLogger(__name__)

# Suffix rules apply at every nesting level, including interface/process maps.
MEASUREMENT_UNITS = {
    "*_bytes": "bytes", "bytes_*": "bytes", "*_percent": "percent",
    "*_mbps": "Mbps", "*_hz": "Hz", "*_seconds": "seconds",
    "packets_*": "packets", "create_time": "Unix seconds",
    "*_ms": "milliseconds", "*_count": "count",
    "errin": "errors", "errout": "errors",
    "dropin": "packets", "dropout": "packets",
}


class LifecycleState(str, Enum):
    """The ordered states of a single-use monitoring client."""

    INITIALIZING = "INITIALIZING"
    READY = "READY"
    MONITORING = "MONITORING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"


def _print_event(event: MonitoringEvent) -> None:
    print(event.serialize(), flush=True)


class EventWorker:
    """Bounded producer queue with one independent consumer.

    Full queues drop the newest event without blocking. Local delivery precedes
    best-effort HTTP delivery. Shutdown drains locally and limits new remote
    attempts to a two second flush window; an in-flight bounded call finishes
    first. Injected sinks/transports must return in finite time.
    """

    def __init__(
        self, *, maxsize: int = 32, transport: EventTransport | None = None,
        local_sink: Callable[[MonitoringEvent], None] | None = None,
    ) -> None:
        if type(maxsize) is not int or maxsize <= 0:
            raise ValueError("maxsize must be a positive integer")
        self.queue: queue.Queue[MonitoringEvent] = queue.Queue(maxsize=maxsize)
        self.transport = transport
        self.local_sink = (
            local_sink if local_sink is not None else _print_event
        )
        self.dropped_events = 0
        self.processed_events = 0
        self.transport_failures = 0
        self.local_failures = 0
        self.remote_skipped_on_shutdown = 0
        self._stop = threading.Event()
        self._enqueue_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._remote_deadline = math.inf
        self._closed = False

    @property
    def alive(self) -> bool:
        """Whether the event consumer thread is running."""
        return self._thread is not None and self._thread.is_alive()

    def enqueue(self, event: MonitoringEvent) -> bool:
        """Accept immediately or count a drop, without delaying a collector."""
        with self._enqueue_lock:
            if self._stop.is_set():
                self.dropped_events += 1
                return False
            try:
                self.queue.put_nowait(event)
            except queue.Full:
                self.dropped_events += 1
                return False
            return True

    def start(self) -> None:
        """Start the consumer once; an already running worker is unchanged."""
        if self.alive:
            return
        if self._closed or self._stop.is_set():
            raise RuntimeError("A stopped event worker cannot be restarted")
        self._thread = threading.Thread(
            target=self._consume, name="sant-events", daemon=False,
        )
        self._thread.start()

    def _consume(self) -> None:
        while not self._stop.is_set() or not self.queue.empty():
            try:
                event = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                try:
                    self.local_sink(event)
                except Exception:
                    self.local_failures += 1
                    if self.local_failures == 1:
                        LOGGER.exception("Local event output failed")
                if self.transport is not None:
                    if time.monotonic() < self._remote_deadline:
                        try:
                            self.transport.send(event)
                        except Exception as exc:
                            self.transport_failures += 1
                            if self.transport_failures == 1:
                                LOGGER.warning(
                                    "Server delivery failed: %s", exc,
                                )
                    else:
                        self.remote_skipped_on_shutdown += 1
                self.processed_events += 1
            finally:
                self.queue.task_done()

    def stop(self, *, flush_timeout: float = 2.0) -> None:
        """Drain local output, join the consumer and close transport."""
        if self._closed:
            return
        if flush_timeout < 0 or not math.isfinite(flush_timeout):
            raise ValueError("flush_timeout must be finite and nonnegative")
        self._remote_deadline = time.monotonic() + flush_timeout
        with self._enqueue_lock:
            self._stop.set()
        if self._thread is None and not self.queue.empty():
            self._thread = threading.Thread(
                target=self._consume, name="sant-events", daemon=False,
            )
            self._thread.start()
        if self._thread is not None:
            if self._thread is threading.current_thread():
                raise RuntimeError("The event consumer cannot join itself")
            self._thread.join()
        if self.transport is not None:
            try:
                self.transport.close()
            except Exception:
                LOGGER.exception("Transport cleanup failed")
        self._closed = True


class SANTClient:
    """Orchestrate collectors with monotonic scheduling and UTC events."""

    def __init__(
        self, config: ClientConfig | None = None, *,
        system_collector: SystemCollector | None = None,
        resource_collector: ResourceCollector | None = None,
        network_collector: NetworkCollector | None = None,
        network_process_collector: NetworkProcessCollector | None = None,
        process_collector: ProcessCollector | None = None,
        transport: EventTransport | None = None,
        local_sink: Callable[[MonitoringEvent], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config if config is not None else ClientConfig()
        self.config.validate()
        self.system_collector = (
            system_collector if system_collector is not None
            else PsutilSystemCollector()
        )
        # Baseline discovery does not allocate monitoring adapters or sockets.
        self.resource_collector = resource_collector
        self.network_collector = network_collector
        self.network_process_collector = network_process_collector
        self.process_collector = process_collector
        self.worker = EventWorker(
            maxsize=self.config.queue_size, transport=transport,
            local_sink=local_sink,
        )
        self.event_queue = self.worker.queue
        self.state = LifecycleState.INITIALIZING
        self.host_id = "unknown-host"
        self.host_snapshot: dict = {}
        self._clock = clock
        self._stop_requested = threading.Event()
        self._sampler: threading.Thread | None = None
        self._inventory: threading.Thread | None = None
        self._sample_lock = threading.Lock()
        self._inventory_lock = threading.Lock()
        self._next_due: dict[str, float] = {}
        self._processes: dict | None = None
        self._unknown_process_pids: set[int] = set()
        self._connections: list[dict] = []
        self._connections_sample_time: float | None = None
        self._connections_status = "disabled"
        self._thresholds: dict[str, bool] = {}
        self.collector_durations_seconds: dict[str, float] = {}
        self.collector_failures: dict[str, int] = {}

    def _initialize_collectors(self) -> None:
        """Allocate monitoring adapters only when sampling is requested."""
        if self.resource_collector is None:
            self.resource_collector = PsutilResourceCollector()
        if self.network_collector is None:
            self.network_collector = PsutilNetworkCollector()
        if (
            self.config.monitor_network_processes
            and self.network_process_collector is None
        ):
            self.network_process_collector = PsutilNetworkProcessCollector()
        if self.config.monitor_processes and self.process_collector is None:
            self.process_collector = PsutilProcessCollector(
                resource_query_budget_seconds=(
                    self.config.process_query_budget_seconds
                ),
                slow_recheck_interval_seconds=(
                    self.config.process_slow_recheck_interval_seconds
                ),
            )

    def _initialize_transport(self) -> None:
        """Load HTTP support only for an explicitly configured monitor."""
        if (
            self.worker.transport is None
            and self.config.server_host is not None
        ):
            from .transport import HttpEventTransport

            self.worker.transport = HttpEventTransport(
                self.config.server_host, self.config.server_port,
                connect_timeout=self.config.connect_timeout,
                read_timeout=self.config.read_timeout,
                max_attempts=self.config.max_attempts,
                retry_backoff=self.config.retry_backoff,
            )

    @property
    def dropped_events(self) -> int:
        """Number of events rejected by a full or closed queue."""
        return self.worker.dropped_events

    def _call(self, name: str, function: Callable[[], dict]) -> dict:
        started = self._clock()
        try:
            return function()
        except Exception as exc:
            self.collector_failures[name] = (
                self.collector_failures.get(name, 0) + 1
            )
            if self.collector_failures[name] == 1:
                LOGGER.warning("Collector %s failed: %s", name, exc)
            return {"available": False, "errors": [{
                "metric": name, "reason": type(exc).__name__,
            }]}
        finally:
            self.collector_durations_seconds[name] = max(
                0.0, self._clock() - started,
            )

    def _event(
        self, event_class: type[MonitoringEvent], source: str, data: dict,
    ) -> MonitoringEvent:
        event = event_class(
            host_id=self.host_id, source=source, data=data,
            units=dict(MEASUREMENT_UNITS),
        )
        self.worker.enqueue(event)
        return event

    def get_host_sys(self) -> dict:
        """Discover a baseline or refresh using the injected system port."""
        return self._call("discovery", self.system_collector.discover)

    def initialize(self, *, emit_event: bool = True) -> dict:
        """Record the baseline once and transition INITIALIZING to READY."""
        if self.state is LifecycleState.READY:
            return self.host_snapshot
        if self.state is not LifecycleState.INITIALIZING:
            raise RuntimeError(
                f"Cannot initialize a client in {self.state.value}"
            )
        self.host_snapshot = self.get_host_sys()
        self.host_id = str(
            self.host_snapshot.get("hostname") or "unknown-host"
        )
        if emit_event:
            self._event(SystemStartupEvent, "discovery", self.host_snapshot)
        now = self._clock()
        self._next_due = {name: now for name in (
            "cpu", "memory", "network", "disk",
        )}
        if (
            self.config.monitor_connections
            or self.config.monitor_network_processes
        ):
            self._next_due["connections"] = now
        if self.config.monitor_processes:
            self._next_due["processes"] = now
        self._next_due["discovery"] = now + self.config.discovery_interval
        self.state = LifecycleState.READY
        return self.host_snapshot

    def _threshold(
        self, metric: str, value: object, threshold: float | None, unit: str,
    ) -> list[MonitoringEvent]:
        if (
            threshold is None or isinstance(value, bool)
            or not isinstance(value, (float, int)) or not math.isfinite(value)
        ):
            return []
        exceeded = value >= threshold
        previous = self._thresholds.get(metric, False)
        self._thresholds[metric] = exceeded
        if previous == exceeded:
            return []
        return [self._event(ResourceThresholdEvent, "thresholds", {
            "metric": metric, "value": value, "threshold": threshold,
            "unit": unit, "state": "exceeded" if exceeded else "recovered",
        })]

    def sync_host_process(
        self, snapshot: dict | None = None,
    ) -> list[MonitoringEvent]:
        """Compare PID/creation-time identities; first inventory is a baseline.

        Unknown creation times or failed/partial inventories cannot establish a
        termination. A later successful inventory resolves these observations.
        """
        if snapshot is None:
            if not self.config.monitor_processes:
                return []
            self._initialize_collectors()
            snapshot = self._call(
                "processes",
                lambda: self.process_collector.snapshot(self._connections),
            )
        if (
            snapshot.get("available") is False
            or not getattr(snapshot, "available", True)
        ):
            return []
        current = {
            key: value for key, value in snapshot.items()
            if isinstance(key, tuple)
        }
        known = {
            key: value for key, value in current.items() if key[1] is not None
        }
        unknown_pids = {key[0] for key in current if key[1] is None}
        previous = self._processes
        previous_unknown = self._unknown_process_pids
        self._unknown_process_pids = unknown_pids
        # Lifecycle comparisons only need identities, not previous inventories.
        self._processes = {
            key: {field: value.get(field) for field in (
                "pid", "name", "create_time",
            )}
            for key, value in known.items()
        }
        events: list[MonitoringEvent] = []
        if previous is not None:
            for identity in previous.keys() - known.keys():
                if identity[0] in unknown_pids:
                    self._processes[identity] = previous[identity]
                else:
                    events.append(self._event(
                        ProcessStoppedEvent, "processes", previous[identity],
                    ))
            previous_known_pids = {identity[0] for identity in previous}
            for identity in known.keys() - previous.keys():
                if (
                    identity[0] not in previous_unknown
                    or identity[0] in previous_known_pids
                ):
                    events.append(self._event(
                        ProcessStartedEvent, "processes", known[identity],
                    ))
        return events

    def _monitor_stats(self) -> dict:
        usage = getattr(self.resource_collector, "sample_self", None)
        return {
            "queue_depth": self.event_queue.qsize(),
            "queue_capacity": self.config.queue_size,
            "dropped_events": self.worker.dropped_events,
            "transport_failures": self.worker.transport_failures,
            "local_failures": self.worker.local_failures,
            "collector_durations_seconds": dict(
                self.collector_durations_seconds,
            ),
            "collector_failures": dict(self.collector_failures),
            "self": self._call("self", usage) if callable(usage) else {},
        }

    def collect_sys_data(
        self, *, force: bool = False,
    ) -> list[MonitoringEvent]:
        """Collect due streams once, never waiting for network delivery."""
        if self.state is LifecycleState.INITIALIZING:
            self.initialize()
        if self.state not in (LifecycleState.READY, LifecycleState.MONITORING):
            raise RuntimeError(f"Cannot sample a client in {self.state.value}")
        self._initialize_collectors()
        return (
            self._collect_fast(force=force)
            + self._collect_inventory(force=force)
        )

    def _due(self, name: str, interval: float, force: bool) -> bool:
        now = self._clock()
        if not force and now < self._next_due[name]:
            return False
        self._next_due[name] = now + interval
        return True

    def _collect_fast(self, *, force: bool = False) -> list[MonitoringEvent]:
        """Collect resources independently from expensive inventories."""
        with self._sample_lock:
            events: list[MonitoringEvent] = []
            health: dict = {}
            if self._due("cpu", self.config.cpu_interval, force):
                health["cpu"] = self._call(
                    "cpu", self.resource_collector.sample_cpu,
                )
                events.extend(self._threshold(
                    "cpu_percent", health["cpu"].get("cpu_percent"),
                    self.config.cpu_threshold_percent, "percent",
                ))
            if self._due("memory", self.config.memory_interval, force):
                health["memory"] = self._call(
                    "memory", self.resource_collector.sample_memory,
                )
                events.extend(self._threshold(
                    "memory_percent", health["memory"].get("memory_percent"),
                    self.config.memory_threshold_percent, "percent",
                ))
            if self._due("disk", self.config.disk_interval, force):
                health["disk_io"] = self._call(
                    "disk", self.resource_collector.sample_disk,
                )
            if health:
                health["monitor"] = self._monitor_stats()
                events.append(self._event(
                    SystemHealthEvent, "resources", health,
                ))
            if self._due("network", self.config.network_interval, force):
                network = self._call(
                    "network", self.network_collector.sample_io,
                )
                events.append(self._event(
                    NetworkActivityEvent, "network_io", network,
                ))
                for name, values in network.get("interfaces", {}).items():
                    for direction in ("sent", "recv"):
                        metric = f"throughput_{direction}_mbps"
                        events.extend(self._threshold(
                            f"{name}.{metric}", values.get(metric),
                            self.config.network_threshold_mbps, "Mbps",
                        ))
            return events

    def _collect_inventory(
        self, *, force: bool = False,
    ) -> list[MonitoringEvent]:
        """Share discovery/socket/process work in one inventory worker."""
        with self._inventory_lock:
            events: list[MonitoringEvent] = []
            if not force and self._due(
                "discovery", self.config.discovery_interval, False,
            ):
                refreshed = self.get_host_sys()
                old_interfaces = self.host_snapshot.get("network_interfaces")
                new_interfaces = refreshed.get("network_interfaces")
                if (
                    new_interfaces is not None
                    and new_interfaces != old_interfaces
                ):
                    events.append(self._event(
                        NetworkInterfaceChangeEvent, "discovery", {
                            "previous": old_interfaces,
                            "current": new_interfaces,
                        },
                    ))
                self.host_snapshot = refreshed
                events.append(self._event(
                    SystemHealthEvent, "discovery", refreshed,
                ))
            collect_connections = (
                self.config.monitor_connections
                or self.config.monitor_network_processes
            )
            if collect_connections and self._due(
                "connections", self.config.connection_interval, force,
            ):
                connections = self._call(
                    "connections", self.network_collector.sample_connections,
                )
                self._connections = (
                    connections.get("connections", [])
                    if self.config.monitor_processes else []
                )
                self._connections_sample_time = self._clock()
                self._connections_status = (
                    "unavailable" if connections.get("available") is False
                    else connections.get("status", "ok")
                )
                if self.config.monitor_connections:
                    events.append(self._event(
                        NetworkActivityEvent, "network_connections",
                        connections,
                    ))
                if self.config.monitor_network_processes:
                    ranking = self._call(
                        "network_processes",
                        lambda: self.network_process_collector.rank(
                            connections,
                            limit=self.config.network_process_limit,
                        ),
                    )
                    if ranking.get("available") is False:
                        ranking["status"] = "unavailable"
                        ranking["processes"] = []
                    events.append(self._event(
                        NetworkActivityEvent, "network_processes", ranking,
                    ))
            if self.config.monitor_processes and self._due(
                "processes", self.config.process_interval, force,
            ):
                processes = self._call(
                    "processes",
                    lambda: self.process_collector.snapshot(self._connections),
                )
                events.extend(self.sync_host_process(processes))
                events.append(self._event(SystemHealthEvent, "processes", {
                    "processes": [value for key, value in processes.items()
                                  if isinstance(key, tuple)],
                    "available": getattr(
                        processes, "available",
                        processes.get("available", True),
                    ),
                    "errors": getattr(
                        processes, "errors", processes.get("errors", []),
                    ),
                    "connections_status": self._connections_status,
                    "connections_age_seconds": (
                        max(0.0, self._clock() - self._connections_sample_time)
                        if self._connections_sample_time is not None else None
                    ),
                }))
            return events

    def collect_once(self) -> list[MonitoringEvent]:
        """Force each stream once, using the existing discovery snapshot."""
        return self.collect_sys_data(force=True)

    def _sample_loop(self, *, inventory: bool = False) -> None:
        intervals = (
            {name: interval for name, interval in (
                ("discovery", self.config.discovery_interval),
                ("connections", self.config.connection_interval),
                ("processes", self.config.process_interval),
            ) if name in self._next_due}
            if inventory else
            {"cpu": self.config.cpu_interval,
             "memory": self.config.memory_interval,
             "network": self.config.network_interval,
             "disk": self.config.disk_interval}
        )
        try:
            while not self._stop_requested.is_set():
                if inventory:
                    self._collect_inventory()
                else:
                    self._collect_fast()
                now = self._clock()
                for name, interval in intervals.items():
                    # Overruns wait a normal interval instead of catching up.
                    if self._next_due[name] <= now:
                        self._next_due[name] = now + interval
                wait = max(
                    0.001,
                    min(self._next_due[name] for name in intervals) - now,
                )
                self._stop_requested.wait(wait)
        except Exception:
            if self.state not in (
                LifecycleState.STOPPING, LifecycleState.STOPPED,
            ):
                LOGGER.exception("Monitoring loop failed")
            self._stop_requested.set()

    def start(self) -> None:
        """Start independent resource, inventory and event consumer threads."""
        if self.state is LifecycleState.MONITORING:
            return
        if self.state is LifecycleState.INITIALIZING:
            self.initialize()
        if self.state is not LifecycleState.READY:
            raise RuntimeError("A stopped client cannot be restarted")
        self._initialize_collectors()
        self._initialize_transport()
        self.worker.start()
        self.state = LifecycleState.MONITORING
        self._sampler = threading.Thread(
            target=self._sample_loop, name="sant-sampler", daemon=False,
        )
        self._inventory = threading.Thread(
            target=self._sample_loop, kwargs={"inventory": True},
            name="sant-inventory", daemon=False,
        )
        self._sampler.start()
        self._inventory.start()

    def request_stop(self) -> None:
        """Wake the run loop; safe for Python signal handlers."""
        self._stop_requested.set()

    def stop(self) -> None:
        """Stop sampling, flush output, join workers and close adapters."""
        if self.state is LifecycleState.STOPPED:
            return
        self.state = LifecycleState.STOPPING
        self._stop_requested.set()
        for worker in (self._sampler, self._inventory):
            if worker is not None and worker is not threading.current_thread():
                worker.join()
        try:
            self.worker.stop()
        finally:
            for collector in (
                self.system_collector, self.resource_collector,
                self.network_collector, self.process_collector,
                self.network_process_collector,
            ):
                close = getattr(collector, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        LOGGER.exception("Collector cleanup failed")
            self._processes = None
            self._unknown_process_pids.clear()
            self._connections.clear()
            self.state = LifecycleState.STOPPED

    def run_baseline(self) -> dict:
        """Discover and report locally without starting monitoring workers."""
        try:
            baseline = self.initialize(emit_event=False)
            event = SystemStartupEvent(
                host_id=self.host_id, source="discovery", data=baseline,
                units=dict(MEASUREMENT_UNITS),
            )
            self.worker.local_sink(event)
            return baseline
        finally:
            self.stop()

    def run_once(self) -> dict:
        """Discover, sample each stream, deliver events, and stop."""
        try:
            baseline = self.initialize()
            self._initialize_transport()
            self.worker.start()
            self.state = LifecycleState.MONITORING
            self.collect_once()
            return baseline
        finally:
            self.stop()

    def run(self, *, duration: float | None = None) -> None:
        """Monitor until requested, interrupted, or a duration elapses."""
        if duration is not None and (
            duration <= 0 or not math.isfinite(duration)
        ):
            raise ValueError("duration must be finite and positive")
        try:
            self.start()
            deadline = (
                time.monotonic() + duration if duration is not None
                else math.inf
            )
            while not self._stop_requested.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                # Finite waits let Python 3.12 on Windows dispatch signals.
                self._stop_requested.wait(min(0.25, remaining))
        except KeyboardInterrupt:
            self.request_stop()
        finally:
            self.stop()
