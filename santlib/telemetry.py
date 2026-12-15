"""Collect or replay the flat telemetry batches consumed by SANT detectors."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import sys
import time
from typing import TextIO

from .events import validate_json_data


def collect_telemetry_snapshot(host_name: str | None = None) -> dict:
    """Read current CPU, memory, process names and host metadata.

    The batch iterator primes psutil's CPU measurement before collecting. No
    synthetic readings or process names are substituted for unavailable data.
    """
    import platform
    import socket

    import psutil

    names: set[str] = set()
    for process in psutil.process_iter(["name"]):
        try:
            name = process.info.get("name")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if name:
            names.add(name)

    return {
        "host": host_name if host_name is not None else socket.gethostname(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cpu": float(psutil.cpu_percent(interval=None)),
        "memory": float(psutil.virtual_memory().percent),
        "process_list": sorted(names),
        "os": {
            "name": platform.system(),
            "version": platform.release(),
            "architecture": platform.machine(),
        },
    }


def _copy_event(event: dict) -> dict:
    """Copy and validate one detector snapshot without changing its source."""
    if not isinstance(event, dict):
        raise ValueError("Each telemetry event must be an object")
    result = deepcopy(event)
    required = {"host", "timestamp", "cpu", "memory", "process_list", "os"}
    if not required.issubset(result):
        missing = ", ".join(sorted(required - result.keys()))
        raise ValueError(f"Telemetry event is missing fields: {missing}")
    if not isinstance(result["host"], str) or not result["host"].strip():
        raise ValueError("Telemetry host must be a nonempty string")
    timestamp = result["timestamp"]
    if isinstance(timestamp, datetime):
        timestamp = timestamp.isoformat()
        result["timestamp"] = timestamp
    if not isinstance(timestamp, str):
        raise ValueError("Telemetry timestamp must be an ISO 8601 string or datetime")
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Telemetry timestamp must be an ISO 8601 string") from exc
    for metric in ("cpu", "memory"):
        value = result[metric]
        if (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 100
        ):
            raise ValueError(f"Telemetry {metric} must be a finite percentage from 0 to 100")
    names = result["process_list"]
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("Telemetry process_list must be a list of process names")
    os_info = result["os"]
    if not isinstance(os_info, dict) or not all(
        isinstance(os_info.get(field), str) and os_info[field].strip()
        for field in ("name", "version", "architecture")
    ):
        raise ValueError("Telemetry os must contain name, version and architecture")
    validate_json_data(result)
    return result


def iter_telemetry_batches(
    *, replay: Iterable[dict] | None = None, batch_size: int = 60,
    host_name: str | None = None,
) -> Iterator[list[dict]]:
    """Yield batches of current readings or supplied one-second snapshots.

    Live collection measures every second until the caller stops iteration.
    Replay consumes only the next batch from the supplied iterable, preserves
    its timestamps and values, and never queries the host or waits. A replay
    must end at a batch boundary; partial batches raise ``ValueError``.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if host_name is not None and (
        not isinstance(host_name, str) or not host_name.strip()
    ):
        raise ValueError("host_name must be a nonempty string")

    source = iter(replay) if replay is not None else None
    if source is None:
        import psutil

        psutil.cpu_percent(interval=None)
        deadline = time.monotonic() + 1.0

    batch: list[dict] = []
    while True:
        if source is None:
            now = time.monotonic()
            # Long pauses between batches skip missed intervals instead of
            # creating a burst of readings with invented past timestamps.
            if now > deadline:
                deadline = now
            time.sleep(max(0.0, deadline - now))
            event = collect_telemetry_snapshot(host_name=host_name)
            deadline += 1.0
        else:
            try:
                event = next(source)
            except StopIteration:
                if batch:
                    raise ValueError(
                        f"Replay ended with {len(batch)} events; "
                        f"each batch requires {batch_size} events"
                    )
                return
        batch.append(_copy_event(event))
        if len(batch) == batch_size:
            yield batch
            batch = []


def print_telemetry_batch(batch: list[dict], stream: TextIO | None = None) -> None:
    """Print an entire batch as readable JSON for notebooks or saved replay."""
    destination = sys.stdout if stream is None else stream
    json.dump([_copy_event(event) for event in batch], destination, indent=2, allow_nan=False)
    destination.write("\n")
    destination.flush()
