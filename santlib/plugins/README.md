# SANT Detection Plugins — Internal Architecture & Statistical Design

This document summarizes the internal design, data structures, and statistical methods behind each anomaly detection plugin in **SANT (Systems & Network Telemetry)**.

![SANT Detection Plugins](../../demo/sant_plugins_diagram.png)

All plugins subclass `SANT_Plugin` (`santlib/plugins/plugin_base.py`), accept 60-event telemetry batches via `ingest_batch(batch)`, and return standardized `SANT_Plugin_Resp` objects containing `status`, `alert`, `anomaly_score`, `threshold`, and `culprit`.

---

## 1. OS Allowlist Detector (`santlib/plugins/os_allowlist.py`)

- **Scope & Mode**: `GLOBAL` · Deterministic / Non-parametric (always `DETECTING`, no training phase) · `SINGLE_RESPONSE`.
- **Required Client Fields**: `["os"]`.

### Internals
- Loads a static set $A$ of authorized operating system signatures formatted as `name|version|architecture` from `config/KB/os_allowlist_detector/allowlist.txt`.
- On each incoming batch, validates that every event contains non-empty string values for `os.name`, `os.version`, and `os.architecture`, then performs an $O(1)$ hash-set membership check against $A$.

### Decision Rule
- Evaluates an exact indicator score:

$$s = \mathbb{1}[x \notin A] \in \{0.0, 1.0\}$$

- With a fixed alert threshold of `1.0`, any missing/malformed OS metadata or OS signature outside $A$ immediately triggers an alert with `culprit` set to `Name|Version|Arch` (e.g., `FreeBSD|14.0|amd64`).

---

## 2. Process Allowlist Detector (`santlib/plugins/process_allowlist.py`)

- **Scope & Mode**: `HOST` (per-host) · Hybrid Allowlist + Parametric Online Frequency Model (`LEARNING → DETECTING`) · `MULTIPLE_RESPONSES`.
- **Required Client Fields**: `["timestamp", "process_list"]`.

### Two-Layer Internal Representation
1. **Strict Binary Allowlist**:
   - During `LEARNING` mode, every executing process observed on a host is registered in `self.single_process_stats`.
   - During `DETECTING` mode, any executable that was never seen during learning immediately triggers a zero-trust allowlist violation (`anomaly_score = 1.0`, `culprit = process_name`).

2. **168-Bucket Weekly Temporal Distribution (`SingleProcessDistribution`)**:
   - To capture repeating daily and weekly execution cycles, each known process $p$ maintains $7 \times 24 = 168$ discrete time buckets indexed by `(weekday, hour)` ($d \in \{0,\dots,6\}$, $h \in \{0,\dots,23\}$).
   - Each bucket $(d, h)$ holds an independent `ScalarWelfordNormalizer` (`santlib/welford.py`) tracking the running count $n$, sample mean $\mu$, sum of squared deviations $M_2$, and running population variance $\sigma^2 = M_2 / n$ of that process's **occurrence frequency per 60-second batch** in that time slot.
   - Statistics are updated online in a single pass and $O(1)$ memory via Welford's recurrence:

$$\delta = x_n - \mu_{n-1}, \quad \mu_n = \mu_{n-1} + \frac{\delta}{n}, \quad M_{2,n} = M_{2,n-1} + \delta (x_n - \mu_n), \quad \sigma_n^2 = \frac{M_{2,n}}{n}$$

### Scoring New Data (`DETECTING` Mode)
- For each known process $p$ in an incoming batch, timestamps are aggregated into occurrence counts $c$ per `(weekday, hour)` bucket.
- Each observed count $c$ is standardized against that bucket's frozen historical mean and standard deviation (with variance floor $\varepsilon = 10^{-6}$ to prevent division by zero) and mapped onto $(0, 1)$ via a scaled logistic sigmoid ($s = 0.8$):

$$z = \frac{c - \mu_{p,d,h}}{\sqrt{\max(\sigma_{p,d,h}^2, \varepsilon)}}, \quad \text{score} = \frac{1}{1 + e^{-0.8 z}}$$

- **Statistical Interpretation**:
  - A process running at its historical frequency ($c \approx \mu$) yields $z \approx 0 \implies \text{score} \approx 0.5$ (normal).
  - A weekday-only scheduled job appearing on a weekend (where its weekend bucket has $\mu = 0, \sigma \approx 10^{-3}$) or a process spiking far above its typical rate for that hour produces $z \gg 0 \implies \text{score} \to 1.0$.
  - An alert fires whenever $\text{score} \ge 0.8$ (`ALERT_THRESHOLD`), setting `culprit` to `process@weekday/hour` (e.g., `safe_but_seldom_process@5/4`).

---

## 3. Compute Anomaly Detector (`santlib/plugins/compute.py`)

- **Scope & Mode**: `HOST` (per-host) · Windowed Feature Engineering + Online Welford Normalization + Streaming Half-Space Trees (`LEARNING → DETECTING`) · `SINGLE_RESPONSE`.
- **Required Client Fields**: `["timestamp", "cpu", "memory"]`.

### Stage 1 — Windowed Feature Extraction (`ComputeBatchFeatureExtractor`)
Each 60-second batch (60 1-second readings) is summarized into **16 features**:
- **CPU (6) & RAM (6)**: `mean`, `std`, `min`, `max`, `p95` (95th percentile), and intra-minute Ordinary Least Squares (OLS) linear slope:

$$\beta = \frac{\sum_{i=0}^{59} (t_i - \bar{t})(y_i - \bar{y})}{\sum_{i=0}^{59} (t_i - \bar{t})^2}$$

  The OLS slope captures monotonic ramps within a minute (such as memory leaks).
- **Cross-Metric Interaction (1)**: `cpu_ram_ratio` ($\bar{c} / (\bar{r} + 10^{-5})$), capturing divergence between CPU and memory utilization (e.g., runaway CPU with flat RAM).
- **Cyclical & Calendar Time Encodings (3)**: $\sin(2\pi h / 24)$ and $\cos(2\pi h / 24)$ (eliminating the artificial discontinuity between 23:59 and 00:00) plus a binary `is_weekend` indicator capturing weekday vs. weekend traffic regimes.

### Stage 2 — Online Welford Normalization (`MultivariateWelfordNormalizer`)
- Because Half-Space Trees require bounded feature domains in $[0, 1]^d$, each of the 16 features is independently normalized online via Welford's running mean and variance (`initial_var = 1.0`) and squashed into $(0, 1)$ using the scaled logistic sigmoid:

$$z_j = \frac{x_j - \mu_j}{\sqrt{\max(\sigma_j^2, \varepsilon)}}, \quad u_j = \frac{1}{1 + e^{-0.8 z_j}}$$

### Stage 3 — Half-Space Trees (`river.anomaly.HalfSpaceTrees`)
- **What Half-Space Trees Are**: An unsupervised, streaming ensemble of random binary space-partitioning trees ($T = 50$ trees, max depth $h = 8 \implies 2^8 = 256$ leaves per tree) defined over the unit hypercube $[0, 1]^{16}$. Unlike batch Isolation Forests, split axes and cutpoints are chosen randomly at initialization and never rebuilt; instead, each tree tracks **mass** (observation counts per node) across a sliding reference window (`window_size = 1440`, i.e., 24 hours). Normal operating regimes accumulate high node mass, whereas anomalies fall into sparse, low-mass leaves and receive high anomaly scores in $[0, 1]$.
- **Warm-Up & Threshold Locking**:
  - In `LEARNING` mode, each normalized vector is scored against prior reference mass *before* calling `learn_one()`.
  - Once warm-up completes ($2 \times \text{window\\_size}$ batches so reference mass is populated), baseline anomaly scores are collected.
  - Calling `lock_for_detection()` freezes both the Welford normalizer and tree mass and sets a non-parametric **empirical quantile threshold** $\tau$ at the **98th percentile** of post-warmup baseline scores.

### Classification, Debouncing & Root-Cause Attribution (`DETECTING` Mode)
- New batches are normalized and scored strictly read-only against the frozen model. A batch is marked as an outlier when $\text{score} > \tau$.
- **Persistence Filter**: To suppress transient single-minute noise spikes, an alert fires only after `persist_batches = 2` consecutive outlier batches.
- **Root-Cause Attribution**: When an alert triggers, the culprit is attributed to the non-calendar metric feature exhibiting the largest standardized deviation (absolute z-score) from its learned baseline:

$$
\text{culprit} = \arg\max_{f \notin \{\text{hour\\_sin}, \text{hour\\_cos}, \text{is\\_weekend}\}} \frac{|x\\_f - \mu_f|}{\sqrt{\max(\sigma_f^2, \varepsilon)}}
$$
