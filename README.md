# Systems Agnostic Network Tool (SANT) Client

SANT collects a host baseline and displays live CPU, memory, storage and network
metrics in the console. The terminal dashboard updates existing values as new
samples arrive, including a compact list of the top five network processes.
Full process inventories and raw socket lists are disabled by default to keep
memory use low. Monitoring runs in the terminal and stays local by default;
HTTP event delivery can be enabled explicitly. Python 3.12-3.14 is supported.

## Install

Run from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`. SANT runs without
administrator privileges; individual metrics depend on OS support and
permissions. Unavailable or denied metrics are reported clearly.

## View live metrics

```powershell
python sant_client.py
```

CPU, memory and network measurements refresh every second by default. Disk I/O
counters refresh every five seconds; disk capacity and hardware information
refresh every 300 seconds. The dashboard shows these values alongside SANT's
own memory and CPU usage, queue depth, dropped events and delivery failures.
Press Ctrl+C to stop; shutdown joins workers and restores the terminal cursor.
`--monitor` explicitly selects the same live mode. A short run is useful for
checking updates:

```powershell
python sant_client.py --duration 10
```

The dashboard summarizes up to two storage volumes and shows inventory counts
when enabled. Use `--once` for the complete host baseline or `--json` for all
collected measurement data.

When output is redirected or the terminal cannot update in place, the client
prints readable status lines. `--json` selects JSON lines for tools, and
`--quiet` suppresses local event output. Warnings and errors can still appear
on standard error. No telemetry history is retained by the dashboard.

## Inspect one baseline

```powershell
python sant_client.py --once
```

`--once` prints the local host report and exits without starting workers or
enumerating processes and sockets. The report shows hostname, OS,
architecture, Python version, UTC boot time, CPU cores/frequency/utilization,
RAM totals and usage, local disk capacities, and interface addresses/status,
MTU, link speed and duplex. Human output uses GiB/MiB and GHz where appropriate;
collected data retains explicit bytes and Hz. Unsupported values are displayed
as `unavailable` rather than stopping collection.

For a structured JSON snapshot or silent validation:

```powershell
python sant_client.py --once --json
python sant_client.py --once --quiet
```

`--once --json` writes one `system_startup` event containing the baseline.
Baseline mode always stays local, even when a server is configured. Immediate
CPU utilization can be zero before sufficient sampling time has elapsed; use
monitoring mode to observe utilization over time.

## Top network processes

Live mode lists up to five process names, PIDs, and total/TCP/UDP socket counts
by default. The list refreshes every ten seconds, using `connection_interval`.
Choose a different list size or disable the feature:

```powershell
python sant_client.py --top-processes 10
python sant_client.py --no-network-processes
```

The ranking orders processes by connection count, with ties ordered by PID.
It counts TCP sockets except `LISTEN`, `CLOSED`, and `TIME_WAIT`, plus UDP
sockets. These counts describe socket ownership; an open socket may be idle,
and the list does not measure per-process bandwidth. Sockets without an
accessible PID are counted separately; unavailable process names are reported
clearly. Permission-denied observations are shown as unavailable.

Only the names of the top-ranked processes are queried; the client does not
enumerate all processes to produce this list. JSON mode includes the compact
ranking with `source` set to `network_processes`. `--once` remains a hardware
baseline and does not collect this list.

`--top-processes N` accepts 1-20 entries and enables the list even when
`monitor_network_processes` is disabled in the configuration. On smaller
terminals, the dashboard clips rows to fit; JSON and plain output include the
full selected ranking.

## Optional inventories

Resource/interface counters and the compact network-process ranking are
collected by default. To include full process and socket inventories:

```powershell
python sant_client.py --monitor --include-processes --include-connections
```

Process inventories refresh every five seconds by default, using
`process_interval`. Socket inventories use `connection_interval`, shared with
the network-process list. The human dashboard shows inventory counts; add
`--json` to output the full collected records:

```powershell
python sant_client.py --duration 10 --include-processes --include-connections --json
```

## Telemetry batches and replay

Batch mode collects 60 one-second snapshots for the server's detectors. Each
event contains `host`, a UTC `timestamp`, CPU and memory percentages in `cpu`
and `memory`, `process_list` (distinct observed process names), and `os`
metadata with `name`, `version`, and `architecture`. CPU, memory and the
process list are sampled again for every event. Collection takes about one
minute; inaccessible process names are skipped.

Print a complete JSON batch locally, or send one to the server:

```powershell
python sant_client.py --print-batch
python sant_client.py --batch --server-host 127.0.0.1 --server-port 8456
```

`--print-batch` prints instead of sending, including when a configuration file
specifies a server. It is also useful for displaying a batch in a notebook.

Replay uses supplied events instead of querying the host. Save a flat JSON
array of events to `telemetry.json`, with one-second timestamps and a total
length that is a multiple of 60. A 120-event array produces two 60-event
batches. Replay preserves supplied values and timestamps and runs without
waiting between events; an incomplete final batch is rejected.

```powershell
python sant_client.py --replay telemetry.json --print-batch
python sant_client.py --replay telemetry.json --server-host 127.0.0.1
```

Python and notebook callers use the same generator for collection and replay:

```python
from datetime import datetime, timedelta, timezone
from sant_client import iter_telemetry_batches, print_telemetry_batch

start = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
events = [
    {
        "host": "demo-host",
        "timestamp": (start + timedelta(seconds=i)).isoformat(),
        "cpu": 95.0 if i >= 60 else 20.0,
        "memory": 40.0,
        "process_list": ["python", "worker"] if i >= 60 else ["python"],
        "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"},
    }
    for i in range(120)
]
for batch in iter_telemetry_batches(replay=events):
    print_telemetry_batch(batch)
```

Calling `next(iter_telemetry_batches())` collects one live batch. The legacy
`generate_telemetry_batch()` helper returns one batch as a list. The notebook
[`sant_demo.ipynb`](sant_demo.ipynb) includes the replay-and-print example before
the detector training sections.

## Command-line reference

Run `python sant_client.py --help` to display usage. Available options are:

| Option | Behavior |
| --- | --- |
| `-h`, `--help` | Show usage and exit. |
| `--config PATH` | Load a JSON client configuration file. |
| `--monitor` | Run continuous monitoring; this is the default mode. |
| `--once` | Print one local host baseline and exit. |
| `--batch` | Collect and send one batch of 60 one-second telemetry events. |
| `--print-batch` | Collect or replay batches and print JSON instead of sending. |
| `--replay PATH` | Read a flat JSON event array and replay complete 60-event batches. |
| `--batch-size N` | Set the batch size; the CLI requires 60 for detector compatibility. |
| `--duration SECONDS` | Stop monitoring after a finite, positive number of seconds; fractions are allowed. |
| `--include-processes` | Enable full process inventories during monitoring. |
| `--include-connections` | Enable full socket inventories during monitoring. |
| `--top-processes N` | Enable the network-process ranking with 1-20 rows; the default limit is 5. |
| `--no-network-processes` | Disable the network-process ranking. |
| `--json` | Write structured events as JSON lines to standard output. |
| `--quiet` | Suppress local event output; warnings and errors may still be logged. |
| `--server-host HOST` | Enable HTTP event delivery to a hostname or IP address, supplied without a URL. |
| `--server-port PORT` | Set the server TCP port, from 1-65535; the default is 8456. |
| `--offline` | Disable server delivery, overriding both configuration and `--server-host`. |

`--once`, `--monitor`, `--batch`, and `--replay` are mutually exclusive.
`--duration` applies only to monitoring. `--once` cannot be combined with
inventory options or `--top-processes`. `--print-batch` can be used alone or
with `--batch` or `--replay`; it is mutually exclusive with `--json` and
`--quiet`. `--top-processes` and `--no-network-processes` are mutually
exclusive. Invalid options and configuration are rejected before collection
starts. In batch and replay modes, `--offline` prints locally without sending.

## Optional server delivery

The default `server_host` is `null`, so monitoring requires no server. To send
structured events to a compatible HTTP endpoint while keeping local output:

```powershell
python sant_client.py --server-host 127.0.0.1 --server-port 8456
```

The client posts JSON event envelopes to `/events`. A port alone does not
enable delivery; a host must be supplied through `--server-host` or the
configuration file. `--json` and `--quiet` control local output independently
of server delivery.

Use `--offline` to keep a run local even when a configuration file specifies
a server:

```powershell
python sant_client.py --config config/client.json --offline
```

Connection and read timeouts default to one second each, with up to two
attempts per event and a 0.1-second retry backoff. Delivery failures are
reported and monitoring continues. Failed deliveries are not saved for later
replay. `--once` collects its local baseline without starting HTTP delivery.

## Configuration and memory use

Pass `--config config/client.json` to load the supplied configuration:

```powershell
python sant_client.py --config config/client.json
```

The file is loaded only when `--config` is supplied. Omitted settings use
`ClientConfig` defaults, and explicit CLI settings override values from the
file. For example, `--include-processes` enables the matching inventory and
`--top-processes 10` enables the ranking with ten rows. The supplied settings
and defaults are:

```json
{
  "cpu_interval": 1.0,
  "memory_interval": 1.0,
  "network_interval": 1.0,
  "disk_interval": 5.0,
  "process_interval": 5.0,
  "connection_interval": 10.0,
  "discovery_interval": 300.0,
  "monitor_processes": false,
  "monitor_connections": false,
  "monitor_network_processes": true,
  "network_process_limit": 5,
  "process_query_budget_seconds": 0.1,
  "process_slow_recheck_interval_seconds": 60.0,
  "queue_size": 32,
  "cpu_threshold_percent": 90.0,
  "memory_threshold_percent": 90.0,
  "network_threshold_mbps": null,
  "server_host": null,
  "server_port": 8456,
  "connect_timeout": 1.0,
  "read_timeout": 1.0,
  "max_attempts": 2,
  "retry_backoff": 0.1
}
```

Sampling intervals are finite positive seconds. Unknown keys and invalid values
are rejected before workers start. CPU and memory thresholds emit events when
usage reaches the configured percentage and when it recovers. Set
`network_threshold_mbps` to a positive value to enable per-interface transmit
and receive throughput threshold events; `null` disables them.

The baseline path creates only the discovery adapter it needs. Monitoring uses
a bounded 32-event queue; full queues drop the newest event and count the loss.
Full process and raw connection inventories are opt-in. The network-process
summary retains only the selected rows, and queries socket information once
per interval even when the full connection inventory is also enabled. Process
change tracking keeps only the identities and names required for comparisons.
Event serialization avoids an extra full copy of the payload. Shutdown clears
retained collection state and joins workers. The dashboard keeps only current
display values without retaining socket inventories or metric history.

Optional process CPU/RAM queries share a 0.1-second work budget per inventory
and rotate between processes. Slow queries are retried after 60 seconds; set
`process_query_budget_seconds` to `null` to disable the budget. The budget is
checked between OS calls and cannot interrupt a call already in progress.
Deferred measurements are `null` with `cpu_sampling_status` or
`memory_sampling_status` explaining why. Per-process CPU measurements include
`cpu_sample_interval_seconds` when valid. The first process identity inventory
can take several seconds on Windows with many protected processes. Socket
associations reuse the cached connection inventory and report its age/status.

Monitoring reports SANT's own resident memory, CPU usage, collector durations,
queue depth and dropped-event count where supported. These are observations,
not performance guarantees; measure the client on the target computer.

## Structured data and architecture

JSON mode emits one event per line with `schema_version` set to `"1.0"`, plus
`event_type`, UTC `timestamp`, `host_id`, `source`, `kind`, `data`, and `units`.
Monitoring includes a startup baseline followed by collected telemetry and
change events. Host identity uses the hostname. Missing values are `null`;
error/status fields explain denied or unsupported observations. Strict JSON
excludes NaN/Infinity and credential fields.

Measurement suffix rules apply at every nesting depth:

| Field name or pattern | Unit |
| --- | --- |
| `*_bytes`, `bytes_*` | bytes |
| `*_percent` | percent |
| `*_mbps` | Mbps |
| `*_hz` | Hz |
| `*_seconds` | seconds |
| `*_ms` | milliseconds |
| `*_count` | count |
| `packets_*`, `dropin`, `dropout` | packets |
| `errin`, `errout` | errors |
| `create_time` | Unix seconds |

Disk and network counters are cumulative; throughput is calculated separately
as `(delta_bytes * 8) / (elapsed_seconds * 1_000_000)`. Initial samples, counter
resets, new interfaces, and invalid intervals report no valid throughput.
Telemetry samples are distinct from process/interface/threshold change events.
Process identity uses PID plus creation time, and inaccessible creation times
are handled conservatively. Thresholds emit transition and recovery events.

`sant_client.py` selects the run mode and output format. `santlib/client.py`
orchestrates the collector ports in `santlib/ports.py`; common adapters live in
`santlib/collectors.py`. `santlib/console.py` formats live metrics and reports, and
`santlib/events.py` defines structured telemetry and change events with strict
serialization. Collectors, clock and output can be injected. The client
schedules resource samples separately from expensive inventories to keep fast
measurements responsive.

For Python callers, `sant_client.py` also exposes `get_host_sys()` to collect a
baseline, `collect_sys_data(client)` to collect due telemetry through an
existing client, and `sync_host_process(client)` to compare process inventories
when process monitoring is enabled.

Automatic OS login-event collection explicitly reports unsupported. The client
does not collect account credentials, command lines, environments, MAC
addresses or packet payloads.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The suite contains client unit tests using mocked host/process/network data and
injected clocks. They cover baseline collection, live console updates and
plain-output fallback, optional inventories, unavailable metrics, rate
calculations, event round trips, network-process ranking, process and threshold
changes, queue behavior, memory retention and worker cleanup. Tests do not open
listening sockets or make real network connections, and need no admin rights
or particular hardware.
