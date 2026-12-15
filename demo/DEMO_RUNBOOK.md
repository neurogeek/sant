# SANT End-to-End Demo Runbook

A systematic 6-step guide for demonstrating **SANT** live in two terminals (or interactively via [sant_presentation.ipynb](file:///Users/neurogeek/Documents/Masters/AAI%20551%20-%20Python/SANT/demo/sant_presentation.ipynb)).

---

## Step 1: Show How the Plugins Work

Run the pytest suite to demonstrate all three plugins (`ComputeAnomalyDetector`, `ProcessAllowlistDetector`, `OSAllowlistDetector`), Welford normalization, and SMTP notification batching:

```bash
python -m pytest -v
```

*(You can also walk through [sant_demo.ipynb](file:///Users/neurogeek/Documents/Masters/AAI%20551%20-%20Python/SANT/sant_demo.ipynb) for an isolated deep dive into each plugin.)*

---

## Step 2: Pre-Train Host Plugins & Generate Recorded Batches

Train `ComputeAnomalyDetector` and `ProcessAllowlistDetector` for `demo-host`, lock them in `DETECTING` mode, and stage their `.ckpt` files in `demo/pretrained_kb/` (keeping `config/KB/` clean for Steps 3–4):

```bash
python demo/pretrain_plugins.py --host demo-host
```

Inspect the staged checkpoints and recorded batch files:

```bash
find demo/pretrained_kb demo/recorded_batches -type f | sort
```

---

## Step 3: Start the Server (Clean Knowledge Base)

Ensure no old host checkpoints exist in `config/KB/`, then launch the server in **Terminal 1**:

```bash
rm -rf config/KB/compute_anomaly_detector config/KB/process_allowlist_detector
python sant_server.py
```

In **Terminal 2**, inspect the initial server status:

```bash
curl -s http://127.0.0.1:8456/status | python -m json.tool
```

Expected: `global_plugins` contains `OS Allowlist Detector` (`DETECTING`), and `host_plugins` is `{}`.

---

## Step 4: Run the Client & Explore On-the-Fly Plugin Initialization

In **Terminal 2**, send a live 60-event telemetry batch as `demo-host`:

```bash
python sant_client.py --batch --host-name demo-host
```

Check `GET /status` again:

```bash
curl -s http://127.0.0.1:8456/status | python -m json.tool
```

Expected: `host_plugins["demo-host"]` now contains `Compute Anomaly Detector` and `Process Allowlist Detector`, both initialized automatically in **`LEARNING`** mode.

---

## Step 5: Swap In the Pre-Trained Plugin Models

Copy the staged `.ckpt` files into `config/KB/` and trigger a live reload via `POST /reload`:

```bash
cp -r demo/pretrained_kb/* config/KB/
curl -s -X POST http://127.0.0.1:8456/reload | python -m json.tool
```

Expected: Both `Compute Anomaly Detector` and `Process Allowlist Detector` for `demo-host` are now loaded from disk in **`DETECTING`** mode — without restarting the server.

---

## Step 6: Replay Pre-Recorded Data to Trigger Alerts

Replay the four pre-recorded scenarios one by one in **Terminal 2**:

```bash
# 1. Clean baseline -> 0 alerts
python demo/replay_batches.py demo/recorded_batches/01_normal.json

# 2. Unauthorized OS -> OS Allowlist Detector alert (FreeBSD|14.0|amd64)
python demo/replay_batches.py demo/recorded_batches/02_os_anomaly.json

# 3. Unseen binary -> Process Allowlist Detector alert (suspicious_process)
python demo/replay_batches.py demo/recorded_batches/03_process_anomaly.json

# 4. Nighttime CPU thrashing (2 consecutive minutes) -> Compute Anomaly Detector alert
python demo/replay_batches.py demo/recorded_batches/04_compute_anomaly.json
```

Inspect the final server status and accumulated alerts:

```bash
curl -s http://127.0.0.1:8456/status | python -m json.tool
```

---

## Resetting After the Demo

Clean up the copied host checkpoints from `config/KB/` before your next run:

```bash
rm -rf config/KB/compute_anomaly_detector config/KB/process_allowlist_detector
```
