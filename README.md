# Systems Agnostic Network Tool (SANT)

**Project for AAI/CPE/EE 551 - Fall 2026**
* David Szemple (`sdavid2@stevens.edu`) | SID: `<TODO: add Stevens ID>`
* Jesus Rivero (`jrivero@stevens.edu`) | SID: 20045161

## Videos

* Part #1 - Introduction: https://youtu.be/lDVSxqbRi0Y
* Part #2 - Technical Deep dive: https://youtu.be/KwBmWhADxF8

## Table of Contents

- [Team Contributions](#team-contributions)
- [Code Highlights & Requirements Map](#code-highlights--requirements-map)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Install](#install)
- [How to run SANT](#how-to-run-sant)
- [SANT Client](#sant-client)
- [SANT Server](#sant-server)
- [Detection Plugins](#detection-plugins)
- [Tests](#tests)


## Team Contributions

* **David Szemple (`sdavid2@stevens.edu`)**: Designed and implemented the cross-platform SANT Client (`sant_client.py`) using Hexagonal Architecture (`santlib/client.py`, `santlib/ports.py`, `santlib/collectors.py`, `santlib/console.py`, `santlib/events.py`, `santlib/config.py`, `santlib/transport.py`), including hardware/process/socket collectors, live terminal dashboard, flat 60-second telemetry batch collection and replay (`santlib/telemetry.py`), client documentation, and telemetry batch tests (`tests/test_telemetry_batches.py`).
* **Jesus Rivero (`jrivero@stevens.edu`)**: Designed and implemented the asynchronous SANT Server (`sant_server.py`, `santlib/config/server_config.py`), HTTP API endpoints (`POST /events`, `GET /status`, `POST /reload`), Knowledge Base checkpointing, Alert Notification Manager (`santlib/notification_manager.py`), online Welford normalizers (`santlib/welford.py`), plugin architecture and all three anomaly detectors (`santlib/plugins/`), client simulator (`tests/client_simulator.py`), server/plugin/notification `pytest` suites, architecture/plugin diagrams, plugin documentation (`santlib/plugins/README.md`), and the end-to-end demo kit and presentation notebook (`demo/`).

## Introduction

As connected systems proliferate, modern cybersecurity threats increasingly involve misused trusted connectivity and anomalous host activity.

**SANT** is a lightweight, performance-focused, cross-platform proof-of-concept security monitoring toolchain designed to continuously collect and analyze host performance (CPU, memory, disk), OS metadata, running processes, and network/socket activity across Linux, macOS, and Windows without requiring administrator privileges.

SANT combines two complementary detection strategies—**allowlist/rule matching** (catching known-bad or unauthorized environments immediately) and **baseline-and-detect anomaly analysis** (learning normal per-host behavior during a `LEARNING` phase and flagging deviations against a frozen baseline in `DETECTING` mode)—across three core sub-systems:

- **Client (`sant_client.py`, `santlib/`)**: Built with a [Hexagonal Architecture](https://alistair.cockburn.us/hexagonal-architecture) (ports and adapters in `santlib/ports.py` and `santlib/collectors.py`) using OS-agnostic Python libraries (`psutil`, `platform`, `socket`) to display live metrics locally and stream 60-second telemetry batches (`santlib/telemetry.py`) over HTTP (`POST /events`).
- **Server & Extensible Plugin Engine (`sant_server.py`, `santlib/plugins/`)**: An asynchronous (`asyncio`) server that ingests client batches and runs pluggable `SANT_Plugin` detectors—fulfilling the project's extensibility stretch goal—combining static global allowlisting (`OSAllowlistDetector`), per-host executable allowlisting with 168-bucket weekly Welford frequency models (`ProcessAllowlistDetector`), and streaming unsupervised ML via `river` Half-Space Trees + multivariate Welford normalization (`ComputeAnomalyDetector`), with versioned checkpoints in `config/KB/` and live reload (`POST /reload`).
- **Alerting System (`santlib/notification_manager.py`, `santlib/config/server_config.py`)**: A configurable, thread-safe queue and batching pipeline (`alert_only`, `batch_size`, `batch_time`, recipient `emails`) that aggregates triggered alerts into formatted notifications (currently printed to console to simulate email delivery without requiring authenticated SMTP relays).

> **Implementation note**: While the initial project proposal explored raw packet capture, OS login-credential tracking, and batch PyTorch CNN-LSTM classification, the implemented system prioritizes lightweight, privacy-preserving host telemetry (explicitly excluding account credentials and packet payloads) paired with single-pass online statistics (`santlib/welford.py`) and streaming Half-Space Trees for low-overhead real-time detection.

## Code Highlights & Requirements Map

### Core Requirements
1. **Classes & Relationships (Inheritance / Composition)**: `SANT_Plugin` → `ComputeAnomalyDetector`, `ProcessAllowlistDetector`, `OSAllowlistDetector` ([`santlib/plugins/plugin_base.py`](santlib/plugins/plugin_base.py), [`santlib/plugins/compute.py`](santlib/plugins/compute.py)); `WelfordNormalizer` → `ScalarWelfordNormalizer`, `MultivariateWelfordNormalizer` ([`santlib/welford.py`](santlib/welford.py)); `SANT_Server` composes `NotificationManager` ([`sant_server.py`](sant_server.py), [`santlib/notification_manager.py`](santlib/notification_manager.py)).
2. **Functional Class Logic**: `ComputeAnomalyDetector.ingest_batch()` / `lock_for_detection()` ([`santlib/plugins/compute.py`](santlib/plugins/compute.py)), `ProcessAllowlistDetector.ingest_batch()` ([`santlib/plugins/process_allowlist.py`](santlib/plugins/process_allowlist.py)), and `SANT_Server.ingest_batch()` ([`sant_server.py`](sant_server.py)).
3. **Meaningful Functions**: `sigmoid()` ([`santlib/welford.py`](santlib/welford.py)), `collect_telemetry_snapshot()` / `iter_telemetry_batches()` ([`santlib/telemetry.py`](santlib/telemetry.py)), and `send_telemetry_batch()` ([`sant_client.py`](sant_client.py)).
4. **Advanced Python Libraries**: `numpy`, `pandas`, and `river` (`HalfSpaceTrees`) for feature extraction and streaming ML ([`santlib/plugins/compute.py`](santlib/plugins/compute.py), [`santlib/welford.py`](santlib/welford.py)); `scikit-learn` (`classification_report`) for evaluation ([`tests/test_compute.py`](tests/test_compute.py)).
5. **Exception Handling & Pytest**: Custom exceptions (`InvalidArgumentError`, `InvalidPluginError`, `FileNotFoundError`) in [`santlib/exceptions.py`](santlib/exceptions.py), handled across [`sant_server.py`](sant_server.py) and [`santlib/plugins/os_allowlist.py`](santlib/plugins/os_allowlist.py); full `pytest` suite in [`tests/`](tests/) (e.g., [`tests/test_server.py`](tests/test_server.py), [`tests/test_welford.py`](tests/test_welford.py), [`tests/test_notification_manager.py`](tests/test_notification_manager.py)).
6. **Data I/O**: Reading `allowlist.txt` ([`santlib/plugins/os_allowlist.py`](santlib/plugins/os_allowlist.py)), saving/loading pickled `.ckpt` models ([`santlib/plugins/plugin_base.py`](santlib/plugins/plugin_base.py), [`sant_server.py`](sant_server.py)), and reading JSON replay files ([`sant_client.py`](sant_client.py)).
7. **Loops & Conditionals**: `for`/`while` loops and `if`/`elif`/`else` branching in `SANT_Server.handle_client()` and `load_existing_plugin_models()` ([`sant_server.py`](sant_server.py)) and `NotificationManager._monitor_loop()` ([`santlib/notification_manager.py`](santlib/notification_manager.py)).
8. **Mutable & Immutable Types**: Mutable `list`, `dict`, `set` (`host_plugins`, `pending_alerts`, `allowlist` in [`sant_server.py`](sant_server.py), [`santlib/plugins/os_allowlist.py`](santlib/plugins/os_allowlist.py)); immutable `int`, `float`, `str`, `tuple` (`SANT_Plugin_Resp` fields and OS tuples in [`santlib/plugins/plugin_base.py`](santlib/plugins/plugin_base.py), [`santlib/plugins/os_allowlist.py`](santlib/plugins/os_allowlist.py)).
9. **`__str__()` & Operator Overloading**: `ScalarWelfordNormalizer.__str__()` and `WelfordNormalizer.__add__()` / `__iadd__()` in [`santlib/welford.py`](santlib/welford.py) (plus `@dataclass` `__eq__` on `SANT_Plugin_Resp`).
10. **Docstrings, Headers & Comments**: Module headers, class/function docstrings, and inline comments across [`sant_server.py`](sant_server.py), [`santlib/config/server_config.py`](santlib/config/server_config.py), [`santlib/notification_manager.py`](santlib/notification_manager.py), and [`santlib/plugins/`](santlib/plugins/).
11. **Using `__name__`**: `if __name__ == "__main__":` guards in [`sant_server.py`](sant_server.py), [`sant_client.py`](sant_client.py), and [`demo/pretrain_plugins.py`](demo/pretrain_plugins.py).

### Additional Python Features
1. **Comprehensions**: Dict/list/set comprehensions in `SingleProcessDistribution.__init__()` ([`santlib/plugins/process_allowlist.py`](santlib/plugins/process_allowlist.py)) and `SANT_Server.get_status()` ([`sant_server.py`](sant_server.py)).
2. **Built-in Modules**: `asyncio`, `pickle`, `json`, `threading`, `email.message`, and `os` ([`sant_server.py`](sant_server.py), [`santlib/notification_manager.py`](santlib/notification_manager.py)).
3. **Generator Function**: `iter_telemetry_batches()` using `yield` ([`santlib/telemetry.py`](santlib/telemetry.py)).
4. **Special Functions (`zip`, `lambda`)**: `dict(zip(self.FEATURE_NAMES, values))` ([`santlib/plugins/compute.py`](santlib/plugins/compute.py)) and `LOG_ERROR = lambda ...` ([`santlib/utils.py`](santlib/utils.py)).
5. **Set Operations**: `required.issubset(result)` and `required - result.keys()` ([`santlib/telemetry.py`](santlib/telemetry.py)).
6. **Decorators, `getattr()`, Closures & Queue**: `@dataclass`, `@property`, `@abstractmethod` ([`santlib/config/server_config.py`](santlib/config/server_config.py), [`santlib/welford.py`](santlib/welford.py)); `getattr()` & `_describe()` closure ([`sant_server.py`](sant_server.py)); bounded `queue.Queue` ([`santlib/client.py`](santlib/client.py)).

## System Architecture

![SANT Architecture Overview](demo/sant_architecture.png)

SANT follows a modular client–server pipeline:

- **Client Layer (`sant_client.py`)**: Collects host telemetry (`CPU`, `RAM`, `process_list`, and `os` metadata) in 60-second batches (or replays pre-recorded / simulated batches) and delivers them over HTTP (`POST /events`).
- **SANT Server (`sant_server.py`)**: Receives and validates telemetry batches, loads configuration from `santlib/config/server_config.py`, manages plugin lifecycles (`GET /status`, `POST /reload`), and persists/restores versioned models and allowlists in the Knowledge Base (`config/KB/`).
- **Detection Plugins (`santlib/plugins/`)**: Global static detectors (`OSAllowlistDetector`) and per-host behavioral/ML detectors (`ProcessAllowlistDetector`, `ComputeAnomalyDetector`) that learn baselines in `LEARNING` mode and emit standardized `SANT_Plugin_Resp` alerts in `DETECTING` mode.
- **Alerting Layer (`santlib/notification_manager.py`)**: Filters, queues, and batches triggered alerts by `batch_size` or `batch_time` before dispatching alert notifications to operators.

## Project Structure

```text
SANT/
├── sant_client.py                     # CLI entry point for live monitoring, baselines, and batch/replay delivery.
├── sant_server.py                     # Asyncio HTTP/TCP server managing plugin lifecycle, ingestion, and alerts.
├── pyproject.toml                     # Package metadata and pytest configuration.
├── requirements.txt                   # Core runtime dependencies.
├── requirements-dev.txt               # Development / test dependencies (pytest).
├── config/
│   └── KB/
│       └── os_allowlist_detector/
│           └── allowlist.txt          # Authorized OS signatures (Name|Version|Architecture).
├── demo/
│   ├── sant_presentation.ipynb        # End-to-end interactive demo notebook (Jupyter / Google Colab).
│   ├── pretrain_plugins.py            # Pre-trains host plugins and generates recorded test batches.
│   ├── replay_batches.py              # Replays recorded JSON batches against a running SANT server.
│   ├── sant_architecture.png          # System architecture diagram.
│   └── sant_plugins_diagram.png       # Detection plugins pipeline diagram.
├── santlib/
│   ├── client.py                      # Core SANTClient orchestration (Hexagonal core).
│   ├── ports.py                       # Abstract collector & transport Protocol interfaces.
│   ├── collectors.py                  # psutil-backed OS, resource, process, and socket adapters.
│   ├── console.py                     # Terminal dashboard and human-readable baseline reporters.
│   ├── events.py                      # Versioned MonitoringEvent schema and strict JSON validation.
│   ├── telemetry.py                   # Flat 60-event batch generator, replay iterator, and JSON printer.
│   ├── transport.py                   # HTTP event transport adapter.
│   ├── config.py                      # ClientConfig frozen dataclass and validation.
│   ├── config/
│   │   ├── client_config.py           # Legacy client address defaults.
│   │   └── server_config.py           # ServerConfig, NotificationManagerConfig, and SANT_PLUGINS registry.
│   ├── notification_manager.py        # Thread-safe alert queue, batch_size/batch_time flusher, simulated email.
│   ├── welford.py                     # Scalar and multivariate online Welford normalizers + sigmoid.
│   ├── exceptions.py                  # Custom SANT exception hierarchy.
│   ├── utils.py                       # Logging helpers.
│   └── plugins/
│       ├── README.md                  # Statistical & mathematical internals of all detection plugins.
│       ├── plugin_base.py             # SANT_Plugin base class, SANT_Plugin_Resp, and checkpoint I/O.
│       ├── os_allowlist.py            # Global static OS allowlist detector.
│       ├── process_allowlist.py       # Per-host process allowlist + 168-bucket weekly Welford detector.
│       └── compute.py                 # Per-host 16-feature extractor + River Half-Space Trees detector.
└── tests/
    ├── client_simulator.py            # Multi-day synthetic telemetry & anomaly generator.
    ├── test_compute.py                # ComputeAnomalyDetector unit & 14-day simulation tests.
    ├── test_notification_manager.py   # NotificationManager batching, timer, and lifecycle tests.
    ├── test_os_allowlist.py           # OSAllowlistDetector unit & checkpoint tests.
    ├── test_plugin_base.py            # SANT_Plugin contract & versioned checkpoint tests.
    ├── test_process_allowlist.py      # ProcessAllowlistDetector unit & 7-day simulation tests.
    ├── test_server.py                 # SANT_Server ingestion, /status, /reload, and async client tests.
    ├── test_telemetry_batches.py      # Client batch collection, replay, and CLI tests.
    └── test_welford.py                # Welford normalizer & sigmoid unit tests.
```

## Install

**Prerequisites**: Python 3.12–3.14 and Git.

Clone the repository and move into the project root:

```bash
git clone https://github.com/neurogeek/sant.git
cd sant
```

Create a virtual environment and install dependencies from the repository root:

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

SANT runs without administrator privileges; individual metrics depend on OS
support and permissions. Unavailable or denied metrics are reported clearly.

**Optional — Test & Notebook dependencies:**

```bash
# Install pytest to run the automated test suite.
python -m pip install -r requirements-dev.txt

# Install Jupyter and ipykernel if you want to run demo/sant_presentation.ipynb locally.
python -m pip install jupyter ipykernel
```

**Jupyter Notebook Kernel Information:**

[`demo/sant_presentation.ipynb`](demo/sant_presentation.ipynb) uses the standard **`Python 3`** kernel (`kernelspec.name = "python3"`, Python **3.12–3.14**, tested on Python 3.14.3).

- **Local Jupyter (macOS / Linux / Windows)**: After activating `.venv`, register the virtual environment as a Jupyter kernel and select **`Python 3 (SANT)`** (or **`Python 3`**) in Jupyter:
  ```bash
  python -m ipykernel install --user --name=sant --display-name="Python 3 (SANT)"
  ```
- **Google Colab**: Use the default **`Python 3`** runtime; the notebook's first code cell automatically clones the repository and installs `requirements.txt`.

**Verify installation:**

```bash
python sant_client.py --once
python -m pytest -q
```

## How to run SANT

There are two main ways to run SANT: interactively via the presentation notebook, or manually by running the server and client processes in separate terminals.

### Option 1: Interactive Notebook (`demo/sant_presentation.ipynb`)

The fastest way to see the full SANT lifecycle end-to-end is to open [`demo/sant_presentation.ipynb`](demo/sant_presentation.ipynb) in Jupyter or Google Colab:

```bash
jupyter notebook demo/sant_presentation.ipynb
```

Running the notebook top-to-bottom walks through how each plugin works, pre-trains host models, launches a live `SANT_Server`, sends a client telemetry batch, hot-reloads the pre-trained checkpoints via `POST /reload`, replays pre-recorded anomaly batches to trigger alerts and simulated email notifications, and runs the full `pytest` suite.

### Option 2: Run the Server and Client Manually

Start the SANT server in one terminal (default: `http://127.0.0.1:8456`, configured in `santlib/config/server_config.py`):

```bash
python sant_server.py
```

In a second terminal, send a 60-event telemetry batch from the client and inspect the server's loaded plugins:

**Linux / macOS:**

```bash
python sant_client.py --batch --host-name demo-host --server-host 127.0.0.1 --server-port 8456
curl -s http://127.0.0.1:8456/status
```

**Windows (PowerShell):**

```powershell
python sant_client.py --batch --host-name demo-host --server-host 127.0.0.1 --server-port 8456
Invoke-RestMethod http://127.0.0.1:8456/status
```

> **Note on plugin learning and pre-training for testing:**
> When a host sends telemetry for the first time, host-specific plugins (`ProcessAllowlistDetector` and `ComputeAnomalyDetector`) are initialized automatically in **`LEARNING`** mode and accumulate baseline behavior without firing alerts (only the static global `OSAllowlistDetector` alerts immediately).
>
> If you are running SANT for testing or demonstrations and want to observe alerts right away, pre-train the host plugins first, copy the checkpoints into `config/KB/`, hot-reload the server, and replay pre-recorded anomaly batches:
>
> **Linux / macOS:**
>
> ```bash
> # 1. Pre-train host checkpoints (staged in demo/pretrained_kb/) and generate test batches.
> python demo/pretrain_plugins.py --host demo-host
>
> # 2. Copy pre-trained checkpoints into the server's Knowledge Base and hot-reload.
> cp -r demo/pretrained_kb/* config/KB/
> curl -s -X POST http://127.0.0.1:8456/reload
>
> # 3. Replay pre-recorded normal and anomalous batches to trigger plugin alerts.
> python demo/replay_batches.py demo/recorded_batches/*.json
> ```
>
> **Windows (PowerShell):**
>
> ```powershell
> # 1. Pre-train host checkpoints (staged in demo/pretrained_kb/) and generate test batches.
> python demo/pretrain_plugins.py --host demo-host
>
> # 2. Copy pre-trained checkpoints into the server's Knowledge Base and hot-reload.
> Copy-Item -Path demo\pretrained_kb\* -Destination config\KB\ -Recurse -Force
> Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8456/reload
>
> # 3. Replay pre-recorded normal and anomalous batches to trigger plugin alerts.
> python demo/replay_batches.py (Get-ChildItem demo\recorded_batches\*.json | Sort-Object Name | ForEach-Object { $_.FullName })
> ```

## SANT Client

SANT collects a host baseline and displays live CPU, memory, storage and network
metrics in the console. The terminal dashboard updates existing values as new
samples arrive, including a compact list of the top five network processes.
Full process inventories and raw socket lists are disabled by default to keep
memory use low. Monitoring runs in the terminal and stays local by default;
HTTP event delivery can be enabled explicitly. Python 3.12-3.14 is supported.

### View live metrics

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

### Inspect one baseline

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

### Top network processes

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

### Optional inventories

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

### Telemetry batches and replay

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
[`demo/sant_presentation.ipynb`](demo/sant_presentation.ipynb) walks through
plugin training, live client–server batching, and pre-recorded telemetry replay.

### Command-line reference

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
| `--host-name HOST_NAME` | Override the `host` identifier attached to generated telemetry batches. |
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

### Optional server delivery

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

### Configuration and memory use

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

### Structured data and architecture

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
serialization. `santlib/telemetry.py` implements flat 60-event detector batch
collection and replay (`collect_telemetry_snapshot`, `iter_telemetry_batches`, and
`print_telemetry_batch`). Collectors, clock and output can be injected. The client
schedules resource samples separately from expensive inventories to keep fast
measurements responsive.

For Python callers, `sant_client.py` also exposes `get_host_sys()` to collect a
baseline, `collect_sys_data(client)` to collect due telemetry through an
existing client, and `sync_host_process(client)` to compare process inventories
when process monitoring is enabled.

Automatic OS login-event collection explicitly reports unsupported. The client
does not collect account credentials, command lines, environments, MAC
addresses or packet payloads.

## SANT Server

`sant_server.py` runs an asynchronous TCP/HTTP server (`SANT_Server`) that
ingests 60-event telemetry batches from SANT clients, routes them through
configured anomaly detection plugins, manages per-host plugin lifecycles and
checkpoints, and dispatches batched alerts via `NotificationManager`. Its
supporting components live in `santlib/config/server_config.py` (configuration
dataclasses), `santlib/notification_manager.py` (alert queuing and batching),
`santlib/welford.py` (online statistics), and `santlib/plugins/` (detection
plugins).

### Running the server

```bash
python sant_server.py
```

`sant_server.py` does not require command-line flags; all runtime settings are
loaded from `santlib/config/server_config.py` (binding to `0.0.0.0:8456` by
default). Press `Ctrl+C` to stop the server cleanly — shutdown invokes
`server.stop()`, stopping the `NotificationManager` background thread and
flushing any remaining queued alerts.

### HTTP API endpoints

| Method & Path | Behavior |
| --- | --- |
| `POST /events` | Accepts a JSON list of at least 60 telemetry event objects (or an object wrapping `"batch"` / `"events"`), validates the batch, initializes missing host plugins in `LEARNING` mode, executes all applicable global and host plugins, enqueues responses into `NotificationManager`, and returns `200 OK` JSON (`status`, `batch_size`, `responses`, `pending_alerts`). Returns `400 Bad Request` when validation fails and `fail_on_invalid_batch=True`. |
| `GET /status` | Returns `200 OK` JSON with `kb_path`, loaded `global_plugins`, per-host `host_plugins` (each plugin's `name`, `version`, and operating `mode`: `LEARNING` or `DETECTING`), and `pending_alerts` count. |
| `POST /reload` | Re-validates `SANT_PLUGINS` and reloads all version-matching global and host checkpoints from the Knowledge Base live without restarting the server, returning the updated status JSON. |

Unsupported HTTP methods return `405 Method Not Allowed`.

### Server configuration (`santlib/config/server_config.py`)

Server settings are defined via two dataclasses and a plugin list in
[`santlib/config/server_config.py`](santlib/config/server_config.py):

**`SERVER = ServerConfig(...)`**

| Field | Default | Description |
| --- | --- | --- |
| `address` | `"0.0.0.0"` | Network interface address the TCP server binds to. |
| `port` | `8456` | TCP port used for client telemetry ingestion and control requests. |
| `knowledge_base_dir_path` | `"config/KB"` | Root directory for allowlists and serialized plugin checkpoints. |
| `fail_on_invalid_batch` | `False` | When `True`, raises an error (HTTP `400`) on invalid batches; when `False`, logs the error and skips the batch. |
| `fail_on_invalid_plugins` | `False` | When `True`, raises `InvalidPluginError` on plugins missing required metadata; when `False`, logs and skips them. |

**`NOTIFICATION_MANAGER = NotificationManagerConfig(...)`**

| Field | Default | Description |
| --- | --- | --- |
| `alert_only` | `True` | When `True`, only responses with `alert=True` are enqueued for notification. |
| `emails` | `[]` | List of recipient email addresses for batched alert notifications. |
| `batch_size` | `10` | Number of queued notifications that triggers an immediate flush. |
| `batch_time` | `60` | Maximum seconds to wait before flushing a partially filled queue. |
| `sender_email` | `"sant-alerts@localhost"` | Sender address placed in the `From` header of alert notifications. |
| `smtp_*` | `localhost:587`, TLS `True` | Optional SMTP relay parameters (`smtp_host`, `smtp_port`, `smtp_username`, `smtp_password`, `smtp_use_tls`). |

> **Note on email dispatch**: `NotificationManager` (`santlib/notification_manager.py`) currently simulates email delivery by formatting an `EmailMessage` and printing it to the console, since most external SMTP servers require authentication.

**`SANT_PLUGINS`**: Ordered list of enabled plugin modules (`compute`, `process_allowlist`, `os_allowlist`) validated and loaded during `server.initialize()` and `server.reload_plugins()`.

### Knowledge Base (`config/KB/`)

The Knowledge Base directory (`SERVER.knowledge_base_dir_path`, default
`config/KB`) stores static plugin inputs and versioned model checkpoints:

```text
config/KB/
├── os_allowlist_detector/
│   ├── allowlist.txt                   # Authorized OS entries (Name|Version|Architecture).
│   └── global/
│       └── model_<version>.ckpt        # Optional global checkpoint.
├── process_allowlist_detector/
│   └── <host_name>/
│       └── model_<version>.ckpt        # Per-host trained ProcessAllowlistDetector.
└── compute_anomaly_detector/
    └── <host_name>/
        └── model_<version>.ckpt        # Per-host trained ComputeAnomalyDetector.
```

- **Global vs. host scope**: Global plugins store checkpoints under `global/`; host-specific plugins store isolated checkpoints under `<host_name>/`.
- **Strict version matching**: During startup and `POST /reload`, only checkpoints whose filename matches the live plugin's `SANT_MODULE_VERSION` (`model_<version>.ckpt`) are loaded. Older or mismatched checkpoints are never loaded as a fallback; a warning is logged instead.

## Detection Plugins

![SANT Detection Plugins](demo/sant_plugins_diagram.png)

All detection plugins inherit from `SANT_Plugin` (`santlib/plugins/plugin_base.py`),
ingest 60-event batches via `ingest_batch(batch)`, and return standardized
`SANT_Plugin_Resp` objects (`status`, `alert`, `anomaly_score`, `threshold`,
`culprit`). Behavioral plugins follow a two-phase lifecycle: **`LEARNING`**
(building host baselines without firing alerts) → `lock_for_detection()` →
**`DETECTING`** (read-only scoring against frozen baselines).

SANT ships with three built-in plugins:

- **OS Allowlist Detector (`santlib/plugins/os_allowlist.py`)** — `GLOBAL`, static (always `DETECTING`). Validates OS metadata against approved `Name|Version|Architecture` entries in `allowlist.txt` and immediately alerts on unknown or malformed operating systems.
- **Process Allowlist Detector (`santlib/plugins/process_allowlist.py`)** — `HOST` (`LEARNING` → `DETECTING`). Learns each host's allowed executables and a 168-bucket (`7 days × 24 hours`) Welford frequency distribution per process to catch both unseen binaries and known processes running at unusual days or hours.
- **Compute Anomaly Detector (`santlib/plugins/compute.py`)** — `HOST` (`LEARNING` → `DETECTING`). Extracts 16 statistical, OLS slope, ratio, and cyclical time features per 60-second window, normalizes them online via multivariate Welford + logistic sigmoid, and scores them with River Half-Space Trees (`persist_batches=2`) with z-score root-cause attribution.

For full mathematical details, feature definitions, and statistical internals of each plugin, see [`santlib/plugins/README.md`](santlib/plugins/README.md).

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

The repository's `pytest` suite (`tests/`) also includes unit and integration
tests for `SANT_Server` (plugin validation, checkpoint persistence, batch
ingestion, `GET /status`, and `POST /reload`), `NotificationManager` (filtering,
`batch_size` and `batch_time` flushing, and lifecycle management), Welford
normalizers, and all three detection plugins (`OSAllowlistDetector`,
`ProcessAllowlistDetector`, and `ComputeAnomalyDetector`) using
`tests/client_simulator.py`.
