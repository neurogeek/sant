"""Replays pre-recorded telemetry JSON batch files against a running SANT server."""

import argparse
import json
import os
import sys

# Ensure the repository root is importable when running from any directory.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from sant_client import send_telemetry_batch
from santlib.plugins import plugin_base


def replay_file(file_path: str, server_host: str, server_port: int) -> list[dict]:
    """Loads one or more 60-event batches from a JSON file and sends them to SANT server.

    Args:
        file_path: Path to a JSON file containing a list of batches (or a single batch).
        server_host: Destination SANT server address.
        server_port: Destination SANT server TCP port.

    Returns:
        List of server JSON response dictionaries, one per sent batch.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Support either a list of batches ([[event, ...], ...]) or a single batch ([event, ...]).
    batches = data if (data and isinstance(data[0], list)) else [data]

    results = []
    print(f"\n=== Replaying {os.path.basename(file_path)} ({len(batches)} batch(es)) ===")
    for idx, batch in enumerate(batches, start=1):
        resp = send_telemetry_batch(batch, server_host=server_host, server_port=server_port)
        results.append(resp)

        alerts = [r for r in resp.get("responses", []) if r.get("alert")]
        print(
            f"  Batch {idx}/{len(batches)}: sent {len(batch)} events | "
            f"alerts={len(alerts)} | server pending_alerts={resp.get('pending_alerts')}"
        )
        for alert in alerts:
            mode = plugin_base.operating_mode_to_string(alert["status"])
            print(
                f"    ALERT -> mode={mode} | culprit={alert['culprit']} | "
                f"score={alert['anomaly_score']:.4f} | threshold={alert['threshold']:.4f}"
            )

    return results


def main() -> int:
    """CLI entry point for replaying pre-recorded SANT telemetry files."""
    parser = argparse.ArgumentParser(
        description="Replay pre-recorded telemetry JSON batches to a running SANT server."
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="One or more recorded batch JSON files to send in order.",
    )
    parser.add_argument(
        "--server-host",
        default="127.0.0.1",
        help="SANT server host address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=8456,
        help="SANT server TCP port (default: 8456).",
    )
    args = parser.parse_args()

    for path in args.files:
        replay_file(path, server_host=args.server_host, server_port=args.server_port)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
