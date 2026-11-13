"""Portable psutil adapters with independent, permission-aware measurements.

Counters are cumulative bytes/packets; throughput uses monotonic elapsed time.
Unsupported measurements are null; errors contain operation/error categories.
No command lines, account names, MAC addresses, or credentials are collected.
"""

from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import heapq
import math
import platform
import socket
import time
from typing import Any, Callable

import psutil

from .ports import Measurements, ProcessIdentity


def _number(value: Any, *, integer: bool = False) -> int | float | None:
    """Normalize finite, nonnegative measurements and unavailable sentinels."""
    if value is None or isinstance(value, bool):
        return None
    if integer and isinstance(value, int):
        return value if value >= 0 else None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(result) or result < 0:
        return None
    return int(result) if integer else result


def _attempt(
    operation: str, function: Callable[[], Any], errors: list[str]
) -> Any:
    """Keep unavailable metrics independent and retain error categories."""
    try:
        return function()
    except (psutil.Error, OSError, NotImplementedError, AttributeError,
            ValueError, RuntimeError) as exc:
        errors.append(f"{operation}: {type(exc).__name__}")
        return None


def _memory(record: Any) -> Measurements:
    return {
        "total_bytes": _number(getattr(record, "total", None), integer=True),
        "available_bytes": _number(
            getattr(record, "available", None), integer=True
        ),
        "used_bytes": _number(getattr(record, "used", None), integer=True),
        "memory_percent": _number(getattr(record, "percent", None)),
    }


def _utc_timestamp(seconds: Any) -> str | None:
    value = _number(seconds)
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(value, timezone.utc).isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def _duplex(value: Any) -> str | None:
    if value is None:
        return None
    return {0: "unknown", 1: "half", 2: "full"}.get(value, "unknown")


class PsutilSystemCollector:
    """Discover OS, hardware and interface information independently."""

    def __init__(
        self, psutil_module: Any = psutil, platform_module: Any = platform
    ) -> None:
        self._psutil = psutil_module
        self._platform = platform_module

    def discover(self) -> Measurements:
        """Return a JSON baseline, including capability limitations."""
        errors: list[str] = []

        def query(label: str, function: Callable[[], Any]) -> Any:
            return _attempt(label, function, errors)

        host_name = query("hostname", self._platform.node)
        os_data = {
            "name": query("os.name", self._platform.system),
            "version": query("os.version", self._platform.version),
            "architecture": query("os.architecture", self._platform.machine),
            "python_version": query(
                "os.python_version", self._platform.python_version
            ),
            "boot_time_utc": _utc_timestamp(query(
                "os.boot_time", lambda: self._psutil.boot_time()
            )),
        }
        frequency = query("cpu.frequency", lambda: self._psutil.cpu_freq())
        current_mhz = _number(getattr(frequency, "current", None))
        cpu = {
            "physical_cores": _number(query(
                "cpu.physical_cores",
                lambda: self._psutil.cpu_count(logical=False)
            ), integer=True),
            "logical_cores": _number(query(
                "cpu.logical_cores",
                lambda: self._psutil.cpu_count(logical=True)
            ), integer=True),
            "frequency_hz": (
                current_mhz * 1_000_000 if current_mhz is not None else None
            ),
            "cpu_percent": _number(query(
                "cpu.percent", lambda: self._psutil.cpu_percent(interval=None)
            )),
        }
        memory = _memory(query(
            "memory", lambda: self._psutil.virtual_memory()
        ))
        storage = []
        partitions = query(
            "storage.partitions",
            lambda: self._psutil.disk_partitions(all=False)
        ) or []
        for partition in partitions:
            # Remote volume queries may block and are outside local discovery.
            filesystem = partition.fstype.lower()
            options = getattr(partition, "opts", "").lower().split(",")
            if (
                filesystem in {"nfs", "nfs4", "cifs", "smbfs", "sshfs", "9p"}
                or "remote" in options
                or partition.device.startswith(("\\\\", "//"))
            ):
                continue
            mountpoint = partition.mountpoint
            usage = query(
                f"storage.usage[{mountpoint}]",
                lambda mount=mountpoint: self._psutil.disk_usage(mount)
            )
            storage.append({
                "device": partition.device,
                "mountpoint": mountpoint,
                "filesystem": partition.fstype,
                "total_bytes": _number(
                    getattr(usage, "total", None), integer=True
                ),
                "used_bytes": _number(
                    getattr(usage, "used", None), integer=True
                ),
                "free_bytes": _number(
                    getattr(usage, "free", None), integer=True
                ),
                "disk_percent": _number(getattr(usage, "percent", None)),
            })
        addresses = query(
            "network.addresses", lambda: self._psutil.net_if_addrs()
        ) or {}
        stats = query(
            "network.interfaces", lambda: self._psutil.net_if_stats()
        ) or {}
        interfaces = {}
        for name in sorted(set(addresses) | set(stats)):
            interface_stats = stats.get(name)
            interfaces[name] = {
                "addresses": sorted([
                    {
                        "family": (
                            "IPv4" if address.family == socket.AF_INET
                            else "IPv6"
                        ),
                        "address": address.address,
                    }
                    for address in addresses.get(name, [])
                    if address.family in (socket.AF_INET, socket.AF_INET6)
                ], key=lambda item: (item["family"], item["address"])),
                "is_up": getattr(interface_stats, "isup", None),
                "mtu_bytes": _number(
                    getattr(interface_stats, "mtu", None), integer=True
                ),
                "speed_mbps": _number(
                    getattr(interface_stats, "speed", None)
                ),
                "duplex": _duplex(getattr(interface_stats, "duplex", None)),
            }
        return {
            "hostname": host_name,
            "os": os_data,
            "cpu": cpu,
            "memory": memory,
            "storage": storage,
            "network_interfaces": interfaces,
            "capabilities": {
                "authentication_events": "unsupported",
                "authentication_reason": (
                    "No authorized platform login-event adapter is configured."
                ),
            },
            "errors": errors,
        }


class PsutilResourceCollector:
    """Read nonblocking system resources and the monitor's own footprint."""

    def __init__(self, psutil_module: Any = psutil) -> None:
        self._psutil = psutil_module
        self._initial_errors: list[str] = []
        _attempt(
            "cpu.prime", lambda: self._psutil.cpu_percent(interval=None),
            self._initial_errors,
        )
        self._self_process = _attempt(
            "self.process", lambda: self._psutil.Process(),
            self._initial_errors
        )
        if self._self_process is not None:
            _attempt(
                "self.cpu.prime",
                lambda: self._self_process.cpu_percent(interval=None),
                self._initial_errors,
            )

    def sample_cpu(self) -> Measurements:
        """Measure utilization since the previous nonblocking CPU query."""
        errors: list[str] = []
        value = _attempt(
            "cpu.percent", lambda: self._psutil.cpu_percent(interval=None),
            errors
        )
        return {"cpu_percent": _number(value), "errors": errors}

    def sample_memory(self) -> Measurements:
        """Read physical RAM capacities in bytes and utilization in percent."""
        errors: list[str] = []
        record = _attempt(
            "memory", lambda: self._psutil.virtual_memory(), errors
        )
        return {**_memory(record), "errors": errors}

    def sample_disk(self) -> Measurements:
        """Read cumulative disk counters, independently of throughput."""
        errors: list[str] = []
        counters = _attempt(
            "disk.io", lambda: self._psutil.disk_io_counters(), errors
        )
        fields = {
            "read_bytes": "read_bytes", "write_bytes": "write_bytes",
            "read_count": "read_count", "write_count": "write_count",
            "read_time_ms": "read_time", "write_time_ms": "write_time",
            "busy_time_ms": "busy_time",
        }
        return {
            **{key: _number(getattr(counters, attr, None), integer=True)
               for key, attr in fields.items()},
            "errors": errors,
        }

    def sample_self(self) -> Measurements:
        """Measure SANT process CPU percentage and resident memory bytes."""
        errors = list(self._initial_errors)
        self._initial_errors.clear()
        cpu = _attempt(
            "self.cpu", lambda: self._self_process.cpu_percent(interval=None),
            errors,
        )
        memory = _attempt(
            "self.memory", lambda: self._self_process.memory_info(), errors
        )
        return {
            "cpu_percent": _number(cpu),
            "memory_rss_bytes": _number(
                getattr(memory, "rss", None), integer=True
            ),
            "errors": errors,
        }


def _address(address: Any) -> Measurements | None:
    if not address:
        return None
    if hasattr(address, "ip"):
        return {"address": address.ip, "port": address.port}
    if isinstance(address, (tuple, list)) and len(address) >= 2:
        return {"address": address[0], "port": address[1]}
    return None


class PsutilNetworkCollector:
    """Compute interface rates and separately inventory accessible sockets."""

    def __init__(
        self, psutil_module: Any = psutil,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._psutil = psutil_module
        self._monotonic = monotonic
        self._previous: dict[str, Measurements] = {}
        self._previous_time: float | None = None

    def sample_io(self) -> Measurements:
        """Derive Mbps from byte differences, resetting invalid baselines."""
        errors: list[str] = []
        counters = _attempt(
            "network.io",
            lambda: self._psutil.net_io_counters(pernic=True, nowrap=False),
            errors,
        )
        now = self._monotonic()
        elapsed = (
            now - self._previous_time if self._previous_time is not None
            else None
        )
        if counters is None:
            self._previous = {}
            self._previous_time = None
            return {
                "interfaces": {}, "elapsed_seconds": None,
                "status": "unavailable", "errors": errors,
            }
        valid_elapsed = (
            elapsed is not None and math.isfinite(elapsed) and elapsed > 0
        )
        if elapsed is not None and not valid_elapsed:
            errors.append("network.elapsed_seconds: invalid interval")
        interfaces = {}
        for name, counter in counters.items():
            record = {
                field: _number(getattr(counter, field, None), integer=True)
                for field in (
                    "bytes_sent", "bytes_recv", "packets_sent", "packets_recv",
                    "errin", "errout", "dropin", "dropout",
                )
            }
            previous = self._previous.get(name)
            reset = bool(previous) and any(
                record[field] is not None
                and previous[field] is not None
                and record[field] < previous[field]
                for field in ("bytes_sent", "bytes_recv")
            )
            record["counter_reset"] = reset
            for direction in ("sent", "recv"):
                field = f"bytes_{direction}"
                rate = None
                if (
                    valid_elapsed and previous is not None and not reset
                    and record[field] is not None
                    and previous[field] is not None
                ):
                    rate = (
                        (record[field] - previous[field]) * 8
                        / (elapsed * 1_000_000)
                    )
                record[f"throughput_{direction}_mbps"] = rate
            interfaces[name] = record
        self._previous = interfaces
        self._previous_time = now if math.isfinite(now) else None
        return {
            "interfaces": interfaces,
            "elapsed_seconds": elapsed if valid_elapsed else None,
            "status": "ok", "errors": errors,
        }

    def sample_connections(self) -> Measurements:
        """Read TCP/UDP sockets, explicitly reporting permission denial."""
        errors: list[str] = []
        connections = _attempt(
            "network.connections",
            lambda: self._psutil.net_connections(kind="inet"), errors,
        )
        if connections is None:
            return {
                "connections": [], "status": "unavailable", "errors": errors
            }
        result = []
        for connection in connections:
            family = (
                "IPv4" if connection.family == socket.AF_INET else "IPv6"
            )
            protocol = (
                "TCP" if connection.type == socket.SOCK_STREAM else "UDP"
            )
            result.append({
                "family": family, "protocol": protocol,
                "local_address": _address(connection.laddr),
                "remote_address": _address(connection.raddr),
                "status": connection.status,
                "pid": connection.pid,
            })
        return {"connections": result, "status": "ok", "errors": errors}

    def close(self) -> None:
        """Release cached network counters when monitoring stops."""
        self._previous.clear()
        self._previous_time = None


class PsutilNetworkProcessCollector:
    """Rank current socket ownership without inspecting every process.

    Counts include non-listening TCP connections and UDP sockets. They do not
    measure traffic volume: an open socket may be idle. The caller supplies
    its existing socket inventory, and only selected PIDs need name lookups.
    """

    _TCP_STATES = frozenset({
        "ESTABLISHED", "SYN_SENT", "SYN_RECV", "FIN_WAIT1", "FIN_WAIT2",
        "CLOSE_WAIT", "CLOSING", "LAST_ACK",
    })
    _EXCLUDED_TCP_STATES = frozenset({"LISTEN", "CLOSED", "TIME_WAIT"})

    def __init__(self, psutil_module: Any = psutil) -> None:
        self._psutil = psutil_module

    def rank(
        self, connections: Measurements, limit: int = 5,
    ) -> Measurements:
        """Return up to ``limit`` owners, ordered by socket count then PID."""
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("limit must be an integer in 1..20")
        errors = list(connections.get("errors") or [])
        result: Measurements = {
            "processes": [], "status": "ok", "errors": errors,
            "unattributed_count": 0, "total_connection_count": 0,
            "ranking": "connection_count",
        }
        records = connections.get("connections")
        if (
            connections.get("status", "ok") != "ok"
            or connections.get("available") is False
            or not isinstance(records, list)
        ):
            result["status"] = "unavailable"
            if not errors:
                errors.append("network_processes.inventory: unavailable")
            return result

        counts: dict[int, Measurements] = {}
        invalid_records = 0
        for connection in records:
            if not isinstance(connection, dict):
                invalid_records += 1
                continue
            protocol = connection.get("protocol")
            if protocol == "TCP":
                state = connection.get("status")
                if not isinstance(state, str):
                    invalid_records += 1
                    continue
                if state in self._EXCLUDED_TCP_STATES:
                    continue
                if state not in self._TCP_STATES:
                    invalid_records += 1
                    continue
            elif protocol != "UDP":
                invalid_records += 1
                continue
            result["total_connection_count"] += 1
            pid = connection.get("pid")
            if type(pid) is not int or pid < 0:
                result["unattributed_count"] += 1
                continue
            record = counts.setdefault(pid, {
                "pid": pid, "name": None, "connection_count": 0,
                "tcp_count": 0, "udp_count": 0,
            })
            record["connection_count"] += 1
            record["tcp_count" if protocol == "TCP" else "udp_count"] += 1
        if invalid_records:
            errors.append(
                f"network_processes.records: {invalid_records} invalid"
            )

        selected = heapq.nsmallest(
            limit, counts.values(),
            key=lambda record: (-record["connection_count"], record["pid"]),
        )
        for record in selected:
            pid = record["pid"]
            name = _attempt(
                f"network_processes.name[{pid}]",
                lambda pid=pid: self._psutil.Process(pid).name(), errors,
            )
            record["name"] = name if isinstance(name, str) else None
        result["processes"] = selected
        return result


class ProcessSnapshot(dict[ProcessIdentity, Measurements]):
    """Mapping distinguishing unavailable inventory from no active PIDs."""

    def __init__(self) -> None:
        super().__init__()
        self.available = True
        self.errors: list[str] = []


class PsutilProcessCollector:
    """Inventory identities completely while bounding optional metric overhead.

    Some platforms query all processes internally to obtain one protected
    process's CPU or memory data. Optional queries use a per-cycle time budget,
    fair rotation, and a retry delay for slow instances. The budget is checked
    between queries and cannot interrupt an operating-system call already in
    progress. Identity/name discovery always completes independently.
    """

    def __init__(
        self, psutil_module: Any = psutil,
        monotonic: Callable[[], float] = time.monotonic,
        *, resource_query_budget_seconds: float | None = 0.1,
        slow_recheck_interval_seconds: float = 60.0,
        slow_query_threshold_seconds: float = 0.01,
    ) -> None:
        for name, value in (
            ("resource_query_budget_seconds", resource_query_budget_seconds),
            ("slow_recheck_interval_seconds", slow_recheck_interval_seconds),
            ("slow_query_threshold_seconds", slow_query_threshold_seconds),
        ):
            if value is None and name == "resource_query_budget_seconds":
                continue
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number")
        self._psutil = psutil_module
        self._monotonic = monotonic
        self._query_budget = resource_query_budget_seconds
        self._slow_retry_interval = slow_recheck_interval_seconds
        self._slow_threshold = slow_query_threshold_seconds
        self._retry_after: dict[ProcessIdentity, float] = {}
        self._cpu_sample_times: dict[ProcessIdentity, float] = {}
        self._sampling_cursor = 0

    def _sample_optional(
        self, process: Any, info: Measurements, identity: ProcessIdentity,
        record: Measurements, total_memory: int | float | None,
        errors: list[str],
    ) -> None:
        """Read CPU and RSS together, sharing psutil's per-process cache."""
        pid = identity[0]
        context = (
            process.oneshot() if hasattr(process, "oneshot") else nullcontext()
        )
        with context:
            cpu = (
                info["cpu_percent"] if "cpu_percent" in info else _attempt(
                    f"process[{pid}].cpu",
                    lambda: process.cpu_percent(interval=None), errors,
                )
            )
            memory = (
                info["memory_info"] if "memory_info" in info else _attempt(
                    f"process[{pid}].memory",
                    lambda: process.memory_info(), errors,
                )
            )
        record["cpu_percent"] = _number(cpu)
        record["memory_rss_bytes"] = _number(
            getattr(memory, "rss", None), integer=True
        )
        record["memory_percent"] = (
            _number(info["memory_percent"]) if "memory_percent" in info
            else (
                record["memory_rss_bytes"] / total_memory * 100
                if record["memory_rss_bytes"] is not None and total_memory
                else None
            )
        )
        record["cpu_sampling_status"] = (
            "sampled" if record["cpu_percent"] is not None else "unavailable"
        )
        record["memory_sampling_status"] = (
            "sampled" if record["memory_rss_bytes"] is not None
            else "unavailable"
        )
        if record["cpu_percent"] is not None and "cpu_percent" not in info:
            now = self._monotonic()
            previous = self._cpu_sample_times.get(identity)
            if previous is None:
                record["cpu_percent"] = None
                record["cpu_sampling_status"] = "warming_up"
            elif now > previous:
                record["cpu_sample_interval_seconds"] = now - previous
            else:
                record["cpu_percent"] = None
                record["cpu_sampling_status"] = "invalid_interval"
            self._cpu_sample_times[identity] = now

    def snapshot(
        self, connections: list[Measurements] | None = None
    ) -> ProcessSnapshot:
        """Inspect accessible attributes and retain inaccessible identities.

        Deferred CPU/memory measurements are null with an explicit sampling
        status, never stale observations. The first CPU read primes a baseline.
        Missing creation times remain null; callers should avoid interpreting
        transitions between null and known identities as process changes.
        """
        snapshot = ProcessSnapshot()
        by_pid: dict[int, list[Measurements]] = defaultdict(list)
        for connection in connections or []:
            pid = connection.get("pid")
            if pid is not None:
                by_pid[pid].append(connection)
        attrs = ["pid", "name", "create_time"]
        pending: list[tuple[ProcessIdentity, Any, Measurements]] = []
        try:
            processes = iter(self._psutil.process_iter(
                attrs=attrs, ad_value=None
            ))
            while True:
                started = self._monotonic()
                try:
                    process = next(processes)
                except StopIteration:
                    break
                finished = self._monotonic()
                try:
                    info = process.info
                    pid = info.get("pid", getattr(process, "pid", None))
                    if pid is None:
                        snapshot.errors.append("process.pid: unavailable")
                        continue
                    creation = _number(info.get("create_time"))
                    identity = (pid, creation)
                    snapshot[identity] = {
                        "pid": pid, "name": info.get("name"),
                        "create_time": creation,
                        "cpu_percent": None, "memory_rss_bytes": None,
                        "memory_percent": None,
                        "cpu_sample_interval_seconds": None,
                        "cpu_sampling_status": "deferred_budget",
                        "memory_sampling_status": "deferred_budget",
                        "connections": by_pid.get(pid, []),
                    }
                    if finished - started > self._slow_threshold:
                        self._retry_after.setdefault(
                            identity, finished + self._slow_retry_interval
                        )
                    pending.append((identity, process, info))
                except (psutil.NoSuchProcess, psutil.ZombieProcess):
                    # Processes exiting during inspection are already absent.
                    continue
                except (
                    psutil.AccessDenied, OSError, NotImplementedError
                ) as exc:
                    pid = getattr(process, "pid", None)
                    snapshot.errors.append(
                        f"process[{pid}]: {type(exc).__name__}"
                    )
                    if pid is not None:
                        snapshot[(pid, None)] = {
                            "pid": pid, "name": None, "create_time": None,
                            "cpu_percent": None, "memory_rss_bytes": None,
                            "memory_percent": None,
                            "cpu_sample_interval_seconds": None,
                            "cpu_sampling_status": "unavailable",
                            "memory_sampling_status": "unavailable",
                            "connections": by_pid.get(pid, []),
                        }
        except (psutil.Error, OSError, NotImplementedError) as exc:
            snapshot.available = False
            snapshot.errors.append(f"process.inventory: {type(exc).__name__}")
        self._retry_after = {
            key: value for key, value in self._retry_after.items()
            if key in snapshot
        }
        self._cpu_sample_times = {
            key: value for key, value in self._cpu_sample_times.items()
            if key in snapshot
        }
        memory = _attempt(
            "process.total_memory", lambda: self._psutil.virtual_memory(),
            snapshot.errors,
        )
        total_memory = _number(getattr(memory, "total", None))
        spent = 0.0
        if pending:
            cursor = self._sampling_cursor % len(pending)
            next_cursor = (cursor + 1) % len(pending)
            for offset in range(len(pending)):
                identity, process, info = pending[
                    (cursor + offset) % len(pending)
                ]
                record = snapshot[identity]
                started = self._monotonic()
                if self._retry_after.get(identity, 0) > started:
                    record["cpu_sampling_status"] = "deferred_slow_query"
                    record["memory_sampling_status"] = "deferred_slow_query"
                    continue
                if (
                    self._query_budget is not None
                    and spent >= self._query_budget
                ):
                    continue
                self._sample_optional(
                    process, info, identity, record, total_memory,
                    snapshot.errors
                )
                finished = self._monotonic()
                elapsed = max(0.0, finished - started)
                spent += elapsed
                if elapsed > self._slow_threshold:
                    self._retry_after[identity] = (
                        finished + self._slow_retry_interval
                    )
                else:
                    self._retry_after.pop(identity, None)
                next_cursor = (cursor + offset + 1) % len(pending)
            self._sampling_cursor = next_cursor
        for record in snapshot.values():
            record["unavailable_fields"] = [
                field for field in (
                    "name", "create_time", "cpu_percent", "memory_rss_bytes",
                    "memory_percent",
                ) if record[field] is None
            ]
        return snapshot

    def close(self) -> None:
        """Release adapter state without changing psutil's shared cache."""
        self._retry_after.clear()
        self._cpu_sample_times.clear()
        self._sampling_cursor = 0
