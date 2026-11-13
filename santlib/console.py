"""Readable, stateless console summaries for SANT baseline and telemetry."""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
from typing import Any, Callable, TextIO

from .events import MonitoringEvent


def _text(value: Any) -> str:
    if value is None or value == "":
        return "unavailable"
    return "".join(
        char if char.isprintable() else " " for char in str(value)
    )


def _number(value: Any, suffix: str = "", *, precision: int = 1) -> str:
    if (
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return "unavailable"
    return f"{value:.{precision}f}{suffix}"


def _size(value: Any, unit: str = "GiB") -> str:
    divisor = {"GiB": 1024 ** 3, "MiB": 1024 ** 2}[unit]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "unavailable"
    return _number(value / divisor, f" {unit}", precision=2)


def _clock(event: MonitoringEvent) -> str:
    return event.timestamp.partition("T")[2].removesuffix("Z") + " UTC"


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _error_text(error: Any) -> str:
    if isinstance(error, dict):
        metric = _text(error.get("metric", "measurement"))
        return f"{metric}: {_text(error.get('reason', 'unavailable'))}"
    return _text(error)


def _network_process_lines(data: dict) -> tuple[str, ...]:
    """Format a bounded process ranking without retaining inventory data."""
    lines = ["Top network processes (connection count)"]
    if data.get("status") == "unavailable":
        return (*lines, "  Unavailable for this sample")
    processes = data.get("processes") or []
    if processes:
        lines.append(
            f"  {'PID':>7} {'Process':<28} {'Total':>7} {'TCP':>6} {'UDP':>6}"
        )
        for process in processes[:20]:
            process = _mapping(process)
            name = _text(process.get("name"))[:28]
            pid = _text(process.get("pid"))[:12]
            total = _number(process.get("connection_count"), precision=0)
            tcp = _number(process.get("tcp_count"), precision=0)
            udp = _number(process.get("udp_count"), precision=0)
            lines.append(
                f"  {pid:>7} {name:<28} {total:>7} {tcp:>6} {udp:>6}"
            )
    else:
        lines.append("  No network processes observed")
    unattributed = data.get("unattributed_count")
    if (
        isinstance(unattributed, int) and not isinstance(unattributed, bool)
        and unattributed > 0
    ):
        lines.append(
            f"  {unattributed} socket(s) without an accessible PID"
        )
    return tuple(lines)


class ConsoleReporter:
    """Print readable summaries without retaining events or inventories.

    Startup prints the collected baseline. Periodic telemetry and changes use
    compact lines, so process and connection inventories cannot flood output.
    The caller owns the stream and may also choose JSON output separately.
    """

    __slots__ = ("stream",)

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = sys.stdout if stream is None else stream

    def __call__(self, event: MonitoringEvent) -> None:
        """Render a structured event and flush its human-readable summary."""
        if event.event_type == "system_startup":
            text = self._baseline(event)
        else:
            text = f"[{_clock(event)}] {self._summary(event)}"
        self.stream.write(text + "\n")
        self.stream.flush()

    def _baseline(self, event: MonitoringEvent) -> str:
        data = event.data
        os_info = _mapping(data.get("os"))
        cpu = _mapping(data.get("cpu"))
        memory = _mapping(data.get("memory"))
        frequency = cpu.get("frequency_hz")
        frequency_ghz = (
            frequency / 1_000_000_000
            if isinstance(frequency, (int, float)) else None
        )
        lines = [
            "SANT host baseline",
            f"Collected: {_text(event.timestamp)} (UTC)",
            f"Host:      {_text(data.get('hostname') or event.host_id)}",
            f"OS:        {_text(os_info.get('name'))} "
            f"{_text(os_info.get('version'))} "
            f"({_text(os_info.get('architecture'))})",
            f"Python:    {_text(os_info.get('python_version'))}",
            f"Boot time: {_text(os_info.get('boot_time_utc'))}",
            f"CPU:       {_text(cpu.get('physical_cores'))} physical / "
            f"{_text(cpu.get('logical_cores'))} logical cores; "
            f"{_number(frequency_ghz, ' GHz', precision=2)}; "
            f"usage {_number(cpu.get('cpu_percent'), '%')}",
            f"Memory:    {_size(memory.get('used_bytes'))} used / "
            f"{_size(memory.get('total_bytes'))} total "
            f"({_number(memory.get('memory_percent'), '%')}); "
            f"{_size(memory.get('available_bytes'))} available",
            "",
            "Local storage",
            f"  {'Mount':<20} {'Total':>14} {'Used':>14} "
            f"{'Free':>14} {'Usage':>12}",
        ]
        disks = data.get("storage") or []
        for disk in disks:
            disk = _mapping(disk)
            lines.append(
                f"  {_text(disk.get('mountpoint')):<20} "
                f"{_size(disk.get('total_bytes')):>14} "
                f"{_size(disk.get('used_bytes')):>14} "
                f"{_size(disk.get('free_bytes')):>14} "
                f"{_number(disk.get('disk_percent'), '%'):>12}"
            )
        if not disks:
            lines.append("  No accessible local storage reported.")
        lines.extend(("", "Network interfaces"))
        interfaces = _mapping(data.get("network_interfaces"))
        for name, interface in interfaces.items():
            interface = _mapping(interface)
            state = {True: "up", False: "down"}.get(
                interface.get("is_up"), "unavailable"
            )
            mtu = _number(interface.get("mtu_bytes"), " bytes", precision=0)
            lines.append(
                f"  {_text(name)}: {state}; "
                f"link {_number(interface.get('speed_mbps'), ' Mbps')}; "
                f"MTU {mtu}; duplex {_text(interface.get('duplex'))}"
            )
            addresses = interface.get("addresses") or []
            if addresses:
                lines.extend(
                    f"    {_text(address.get('family'))}: "
                    f"{_text(address.get('address'))}"
                    for address in addresses if isinstance(address, dict)
                )
            else:
                lines.append("    IP addresses unavailable")
        if not interfaces:
            lines.append("  No accessible interfaces reported.")
        capabilities = _mapping(data.get("capabilities"))
        authentication = capabilities.get("authentication_events")
        if authentication is not None:
            lines.extend((
                "", f"Login monitoring: {_text(authentication)}",
            ))
        errors = data.get("errors") or []
        if errors:
            lines.append(
                f"Baseline collected with {len(errors)} unavailable "
                "measurement(s):"
            )
            lines.extend(f"  {_error_text(error)}" for error in errors[:3])
            if len(errors) > 3:
                lines.append(f"  ... and {len(errors) - 3} more")
        else:
            lines.append("Baseline collection complete.")
        return "\n".join(lines)

    def _summary(self, event: MonitoringEvent) -> str:
        data = event.data
        if event.source == "resources":
            cpu = _mapping(data.get("cpu"))
            memory = _mapping(data.get("memory"))
            parts = []
            if "cpu" in data:
                parts.append(f"CPU {_number(cpu.get('cpu_percent'), '%')}")
            if "memory" in data:
                parts.append(
                    f"RAM {_size(memory.get('used_bytes'))} / "
                    f"{_size(memory.get('total_bytes'))} "
                    f"({_number(memory.get('memory_percent'), '%')})"
                )
            if "disk_io" in data:
                disk = _mapping(data.get("disk_io"))
                parts.append(
                    f"Disk I/O totals: read {_size(disk.get('read_bytes'))}, "
                    f"written {_size(disk.get('write_bytes'))}"
                )
            monitor = _mapping(data.get("monitor"))
            own_usage = _mapping(monitor.get("self"))
            if "memory_rss_bytes" in own_usage:
                parts.append(
                    f"SANT RAM {_size(own_usage['memory_rss_bytes'], 'MiB')}"
                )
            if monitor.get("dropped_events"):
                parts.append(f"dropped events {monitor['dropped_events']}")
            return " | ".join(parts) or "Resource measurements unavailable"
        if event.source == "network_io":
            interfaces = _mapping(data.get("interfaces"))
            rates = {}
            for direction in ("sent", "recv"):
                values = [
                    record.get(f"throughput_{direction}_mbps")
                    for record in interfaces.values()
                    if isinstance(record, dict)
                ]
                known = [
                    value for value in values
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool) and math.isfinite(value)
                ]
                rates[direction] = (
                    _number(sum(known), " Mbps") if known else "warming up"
                )
                if known and len(known) < len(values):
                    rates[direction] += (
                        f" ({len(known)}/{len(values)} measured)"
                    )
            if data.get("status") == "unavailable":
                return "Network I/O unavailable"
            return (
                f"Network: TX {rates['sent']} | RX {rates['recv']} | "
                f"{len(interfaces)} interface(s)"
            )
        if event.source == "network_connections":
            if data.get("status") == "unavailable":
                return "Connection inventory unavailable"
            count = len(data.get("connections") or [])
            return f"Connections: {count} observed"
        if event.source == "network_processes":
            return "\n".join(_network_process_lines(data))
        if event.source == "processes" and event.event_type == "system_health":
            if data.get("available") is False:
                return "Process inventory unavailable"
            return f"Processes: {len(data.get('processes') or [])} observed"
        if event.event_type in {"process_started", "process_stopped"}:
            action = (
                "started" if event.event_type.endswith("started")
                else "stopped"
            )
            return (
                f"Process {action}: {_text(data.get('name'))} "
                f"(PID {_text(data.get('pid'))})"
            )
        if event.event_type == "resource_threshold":
            return (
                f"Threshold {_text(data.get('state'))}: "
                f"{_text(data.get('metric'))} "
                f"{_number(data.get('value'))} {_text(data.get('unit'))}; "
                f"limit {_number(data.get('threshold'))}"
            )
        if event.event_type == "network_interface_change":
            previous = _mapping(data.get("previous"))
            current = _mapping(data.get("current"))
            changed = sorted(
                name for name in previous.keys() | current.keys()
                if previous.get(name) != current.get(name)
            )
            names = ", ".join(_text(name) for name in changed)
            return f"Network interfaces changed: {names or 'unavailable'}"
        if event.source == "discovery":
            return "Host baseline refreshed"
        return _text(event.event_type).replace("_", " ").capitalize()


def _terminal_mode(stream: TextIO) -> Callable[[], None] | None:
    """Enable Windows VT output, returning a callback to restore its mode."""
    if os.name != "nt":
        return lambda: None
    try:
        import ctypes
        from ctypes import wintypes
        import msvcrt

        handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
        kernel = ctypes.windll.kernel32
        kernel.GetConsoleMode.argtypes = (
            wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD),
        )
        kernel.GetConsoleMode.restype = wintypes.BOOL
        kernel.SetConsoleMode.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.SetConsoleMode.restype = wintypes.BOOL
        original = wintypes.DWORD()
        if not kernel.GetConsoleMode(handle, ctypes.byref(original)):
            return None
        if not kernel.SetConsoleMode(handle, original.value | 0x0004):
            return None

        def restore() -> None:
            kernel.SetConsoleMode(handle, original.value)

        return restore
    except (AttributeError, OSError, ValueError):
        # Redirected/unsupported consoles use ordinary readable log lines.
        return None


class LiveConsoleReporter:
    """Show current metrics in place without storing event history.

    A terminal updates one bounded display at most four times per second.
    Redirected output uses normal readable lines. Only scalar measurements,
    two volume summaries, bounded process rows and the latest notice are
    retained, never full inventories. ``close`` restores the terminal cursor.
    """

    __slots__ = (
        "stream", "_plain", "_interactive", "_restore_mode", "_monotonic",
        "_metrics", "_last_draw", "_rendered_lines", "_closed",
    )

    def __init__(
        self, stream: TextIO | None = None, *,
        interactive: bool | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.stream = sys.stdout if stream is None else stream
        self._plain = ConsoleReporter(self.stream)
        requested = (
            bool(getattr(self.stream, "isatty", lambda: False)())
            if interactive is None else interactive
        )
        self._restore_mode = (
            _terminal_mode(self.stream)
            if requested and interactive is None else None
        )
        self._interactive = requested and (
            interactive is True or self._restore_mode is not None
        )
        self._monotonic = monotonic
        self._metrics: dict[str, Any] = {}
        self._last_draw = -math.inf
        self._rendered_lines = 0
        self._closed = False

    def __call__(self, event: MonitoringEvent) -> None:
        """Update current values and redraw a throttled terminal dashboard."""
        if self._closed:
            return
        if not self._interactive:
            self._plain(event)
            return
        self._update(event)
        now = self._monotonic()
        if now - self._last_draw >= 0.25:
            self._draw()
            self._last_draw = now

    def _update(self, event: MonitoringEvent) -> None:
        data, metrics = event.data, self._metrics
        metrics["time"] = (
            event.timestamp.partition("T")[2].removesuffix("Z").split(".")[0]
        )
        if event.event_type == "system_startup" or event.source == "discovery":
            os_info = _mapping(data.get("os"))
            cpu = _mapping(data.get("cpu"))
            metrics["host"] = _text(data.get("hostname") or event.host_id)
            metrics["os"] = _text(os_info.get("name"))
            metrics["cores"] = _text(cpu.get("logical_cores"))
            frequency = cpu.get("frequency_hz")
            metrics["frequency_hz"] = frequency
            metrics["cpu_percent"] = cpu.get("cpu_percent")
            self._memory(_mapping(data.get("memory")))
            volumes = data.get("storage") or []
            metrics["storage"] = tuple(
                f"{_text(volume.get('mountpoint'))}: "
                f"{_size(volume.get('used_bytes'))} / "
                f"{_size(volume.get('total_bytes'))} "
                f"({_number(volume.get('disk_percent'), '%')})"
                for volume in volumes[:2] if isinstance(volume, dict)
            )
            metrics["volume_count"] = len(volumes)
            metrics["interfaces"] = len(
                _mapping(data.get("network_interfaces"))
            )
            metrics["notice"] = (
                f"Baseline collected; {len(data.get('errors') or [])} "
                "unavailable measurement(s)"
                if data.get("errors") else "Baseline collected"
            )
        elif event.source == "resources":
            if "cpu" in data:
                metrics["cpu_percent"] = _mapping(data["cpu"]).get(
                    "cpu_percent"
                )
            if "memory" in data:
                self._memory(_mapping(data["memory"]))
            if "disk_io" in data:
                disk = _mapping(data["disk_io"])
                metrics["disk_read_bytes"] = disk.get("read_bytes")
                metrics["disk_write_bytes"] = disk.get("write_bytes")
            monitor = _mapping(data.get("monitor"))
            own = _mapping(monitor.get("self"))
            for key in ("queue_depth", "queue_capacity", "dropped_events",
                        "transport_failures"):
                metrics[key] = monitor.get(key)
            metrics["self_rss_bytes"] = own.get("memory_rss_bytes")
            metrics["self_cpu_percent"] = own.get("cpu_percent")
        elif event.source == "network_io":
            interfaces = _mapping(data.get("interfaces"))
            metrics["interfaces"] = len(interfaces)
            for direction in ("sent", "recv"):
                rate = 0.0
                count = 0
                for record in interfaces.values():
                    value = _mapping(record).get(
                        f"throughput_{direction}_mbps"
                    )
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                    ):
                        rate += value
                        count += 1
                metrics[f"network_{direction}"] = (
                    "unavailable" if data.get("status") == "unavailable"
                    else _number(rate, " Mbps") if count else "warming up"
                )
                if count and count < len(interfaces):
                    metrics[f"network_{direction}"] += (
                        f" ({count}/{len(interfaces)} measured)"
                    )
        elif event.source == "network_connections":
            metrics["connections"] = (
                "unavailable" if data.get("status") == "unavailable"
                else str(len(data.get("connections") or []))
            )
        elif event.source == "network_processes":
            metrics["network_process_lines"] = _network_process_lines(data)
        elif event.source == "processes" and event.kind == "telemetry":
            metrics["processes"] = (
                "unavailable" if data.get("available") is False
                else str(len(data.get("processes") or []))
            )
        if event.kind == "event" and event.event_type != "system_startup":
            metrics["notice"] = self._plain._summary(event)[:160]

    def _memory(self, memory: dict) -> None:
        for key in ("used_bytes", "total_bytes", "available_bytes",
                    "memory_percent"):
            self._metrics[key] = memory.get(key)

    def _frame(self, *, stopped: bool = False) -> list[str]:
        metrics = self._metrics
        frequency = metrics.get("frequency_hz")
        ghz = (
            frequency / 1_000_000_000
            if isinstance(frequency, (int, float)) else None
        )
        lines = [
            "SANT LIVE SYSTEM METRICS",
            f"Host: {_text(metrics.get('host'))} | "
            f"{_text(metrics.get('os'))} | "
            f"{_text(metrics.get('cores'))} logical cores | "
            f"{_number(ghz, ' GHz', precision=2)}",
            f"Updated: {_text(metrics.get('time'))} UTC | "
            + ("Stopped" if stopped else "Ctrl+C to stop"),
            f"CPU       {_number(metrics.get('cpu_percent'), '%')}",
            f"Memory    {_size(metrics.get('used_bytes'))} used / "
            f"{_size(metrics.get('total_bytes'))} total "
            f"({_number(metrics.get('memory_percent'), '%')})",
            f"Available {_size(metrics.get('available_bytes'))}",
            f"Network   TX {metrics.get('network_sent', 'warming up')} | "
            f"RX {metrics.get('network_recv', 'warming up')}",
            f"Interfaces {_text(metrics.get('interfaces'))} observed",
            f"Disk I/O  Read {_size(metrics.get('disk_read_bytes'))} | "
            f"Written {_size(metrics.get('disk_write_bytes'))} (totals)",
        ]
        storage = metrics.get("storage") or ()
        lines.extend(f"Storage   {volume}" for volume in storage)
        if not storage:
            lines.append("Storage   unavailable")
        if metrics.get("volume_count", 0) > len(storage):
            lines.append(
                f"          + {metrics['volume_count'] - len(storage)} "
                "additional volume(s)"
            )
        lines.extend(metrics.get("network_process_lines") or ())
        lines.extend((
            f"SANT RAM  {_size(metrics.get('self_rss_bytes'), 'MiB')} | "
            f"CPU {_number(metrics.get('self_cpu_percent'), '%')}",
            f"Queue     {_text(metrics.get('queue_depth'))} / "
            f"{_text(metrics.get('queue_capacity'))} | "
            f"Dropped {_text(metrics.get('dropped_events'))} | "
            f"Delivery failures {_text(metrics.get('transport_failures'))}",
        ))
        inventories = [
            f"{label}: {metrics[key]}"
            for key, label in (
                ("processes", "Processes"), ("connections", "Connections")
            ) if key in metrics
        ]
        lines.append(" | ".join(inventories) or "Inventories: not collected")
        notice = metrics.get("notice", "Collecting metrics")
        lines.append(f"Status    {notice}")
        return lines

    def _draw(self, *, stopped: bool = False) -> None:
        size = shutil.get_terminal_size(fallback=(100, 24))
        width = max(1, size.columns - 1)
        lines = self._frame(stopped=stopped)[:max(3, size.lines - 1)]
        if not self._rendered_lines:
            self.stream.write("\x1b[?25l")
        else:
            self.stream.write(f"\x1b[{self._rendered_lines}A")
        for line in lines:
            self.stream.write("\x1b[2K" + line[:width] + "\n")
        if self._rendered_lines > len(lines):
            extra = self._rendered_lines - len(lines)
            self.stream.write("\x1b[2K\n" * extra)
            self.stream.write(f"\x1b[{extra}A")
        self._rendered_lines = len(lines)
        self.stream.flush()

    def close(self) -> None:
        """Finish the display and restore the cursor and console mode."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._interactive and self._rendered_lines:
                try:
                    self._draw(stopped=True)
                finally:
                    self.stream.write("\x1b[?25h")
                    self.stream.flush()
        finally:
            if self._restore_mode is not None:
                self._restore_mode()
