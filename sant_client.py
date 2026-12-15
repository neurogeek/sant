"""Display SANT metrics, collect telemetry batches, or replay supplied data."""

# This file connects command-line choices to the reusable SANT components.
# Collection, scheduling and event delivery live in santlib; this entry point
# decides which mode to run, where local output goes and how to shut down.

import argparse
import json
import logging
import signal
import sys
from collections.abc import Iterable
from dataclasses import replace

from santlib.client import SANTClient
from santlib.config import ClientConfig
from santlib.console import ConsoleReporter, LiveConsoleReporter
from santlib.events import MonitoringEvent
from santlib.telemetry import iter_telemetry_batches, print_telemetry_batch


def get_host_sys() -> dict:
    """Collect one host snapshot without starting background workers."""
    # Python callers can request discovery directly without constructing a
    # monitoring client. The returned dictionary contains measurements;
    # formatting it for a person or wrapping it in an event happens elsewhere.
    from santlib.collectors import PsutilSystemCollector

    return PsutilSystemCollector().discover()


def collect_sys_data(client: SANTClient) -> list[MonitoringEvent]:
    """Collect due telemetry through an existing client."""
    # The client owns sampling intervals and queues the resulting events.
    # Reusing it preserves scheduling and change-tracking state between calls;
    # the caller remains responsible for stopping the client when finished.
    return client.collect_sys_data()


def sync_host_process(client: SANTClient) -> list[MonitoringEvent]:
    """Inspect and compare processes through an existing client instance."""
    # Process monitoring must be enabled in the client's configuration. The
    # client compares PID/creation-time identities to detect starts and stops,
    # including PID reuse, and retains the state needed for the next comparison.
    return client.sync_host_process()


def generate_telemetry_batch(
    client: SANTClient | None = None,
    host_name: str | None = None,
    count: int = 60,
    *,
    replay: Iterable[dict] | None = None,
) -> list[dict]:
    """Return one batch of live one-second readings or supplied replay events.

    ``client`` remains accepted for compatibility. Batch collection is separate
    from its monitoring workers. Use ``iter_telemetry_batches`` for a stream of
    batches; replay consumes supplied events without sampling or waiting.
    """
    batches = iter_telemetry_batches(
        replay=replay, batch_size=count, host_name=host_name,
    )
    try:
        return next(batches)
    except StopIteration as exc:
        raise ValueError("Replay data must contain at least one batch") from exc
    finally:
        batches.close()


def send_telemetry_batch(
    batch: list[dict],
    server_host: str = "127.0.0.1",
    server_port: int = 8456,
) -> dict:
    """Delivers a batch of telemetry events via HTTP POST to the SANT server.

    Args:
        batch: List of telemetry event dictionaries.
        server_host: Destination server IP or hostname.
        server_port: Destination server port.

    Returns:
        Decoded JSON server response.

    Raises:
        ConnectionError: If server delivery fails or returns an error status code.
    """
    import http.client
    body = json.dumps(batch, default=str, allow_nan=False).encode("utf-8")
    conn = http.client.HTTPConnection(server_host, server_port, timeout=10.0)
    try:
        conn.request(
            "POST",
            "/events",
            body=body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
                "Connection": "close",
            },
        )
        response = conn.getresponse()
        resp_data = response.read().decode("utf-8")
        if not (200 <= response.status < 300):
            raise ConnectionError(f"Server returned HTTP {response.status}: {resp_data}")
        return json.loads(resp_data) if resp_data else {}
    finally:
        conn.close()


def _write_json(event: MonitoringEvent) -> None:
    # serialize() supplies the validated event envelope, including units and
    # timestamps. Each print produces one JSON line; flushing makes that event
    # immediately available to a tool reading redirected or piped output.
    print(event.serialize(), flush=True)


def _discard_event(event: MonitoringEvent) -> None:
    """Suppress console output when explicitly requested."""
    # A sink with the same signature lets collection and optional server
    # delivery continue normally. Logging is separate, so --quiet can still
    # report warnings and errors through the configured logging handlers.


def _enable_console_interrupts() -> None:
    """Allow Ctrl+C when Windows inherits a shell's ignore-interrupt flag."""
    # The Win32 console API is only available on Windows. Keep these imports
    # inside this branch so the same entry point works on other platforms.
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handler = kernel.SetConsoleCtrlHandler
    # Declare the native argument and return types before calling through
    # ctypes: a handler pointer and BOOL argument, returning a success BOOL.
    handler.argtypes = (ctypes.c_void_p, wintypes.BOOL)
    handler.restype = wintypes.BOOL
    # A NULL handler with False clears an inherited "ignore Ctrl+C" setting.
    # Python's signal.signal handlers below still handle the actual interrupt.
    # Failure is logged so monitoring can continue with the available console.
    if not handler(None, False):
        logging.getLogger(__name__).warning(
            "Could not enable Windows Ctrl+C handling (error %s)",
            ctypes.get_last_error(),
        )


def main(argv: list[str] | None = None) -> int:
    """Validate configuration, run the client and restore signal handlers."""
    # An explicit argv list supports Python callers and unit tests. With None,
    # argparse reads the process arguments, excluding the script name.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Path to a JSON client configuration")
    # Live monitoring is the default; the other modes are explicit choices.
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once", action="store_true",
        help="Collect a local host baseline and exit",
    )
    mode.add_argument(
        "--monitor", action="store_true",
        help="Continuously monitor system resources (default)",
    )
    mode.add_argument(
        "--batch", action="store_true",
        help="Collect 60 one-second telemetry events and send one batch",
    )
    mode.add_argument(
        "--replay", metavar="PATH",
        help="Replay a JSON array of events in complete 60-event batches",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Disable server delivery",
    )
    parser.add_argument(
        "--server-host", help="Server hostname or IP, without a URL",
    )
    parser.add_argument("--server-port", type=int, help="Server TCP port")
    parser.add_argument(
        "--duration", type=float, help="Monitor for this many seconds",
    )
    parser.add_argument(
        "--batch-size", type=int, default=60,
        help="Events per detector batch (must be 60)",
    )
    parser.add_argument(
        "--host-name", default=None,
        help="Optional hostname override for generated telemetry batches",
    )
    # Full inventories involve additional OS queries and can produce large
    # payloads. These switches explicitly enable them in the configuration.
    parser.add_argument(
        "--include-processes", action="store_true",
        help="Include process inventories during monitoring",
    )
    parser.add_argument(
        "--include-connections", action="store_true",
        help="Include socket inventories during monitoring",
    )
    # The compact process ranking shares collected socket data and only looks
    # up selected process names. Its enable/disable switches cannot be combined.
    network_processes = parser.add_mutually_exclusive_group()
    network_processes.add_argument(
        "--top-processes", type=int, metavar="N",
        help="Show the top N network processes by connection count (1-20)",
    )
    network_processes.add_argument(
        "--no-network-processes", action="store_true",
        help="Disable the top network process list",
    )
    # JSON and quiet control monitoring output; print-batch selects local
    # batch output and overrides server delivery.
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--json", action="store_true",
        help="Print machine-readable JSON lines",
    )
    output.add_argument(
        "--quiet", action="store_true", help="Suppress local console output",
    )
    output.add_argument(
        "--print-batch", action="store_true",
        help="Print telemetry batches as JSON instead of sending them",
    )
    args = parser.parse_args(argv)
    batch_mode = args.batch or args.replay is not None or args.print_batch
    monitoring = not args.once and not batch_mode
    if args.print_batch and (args.once or args.monitor):
        parser.error("--print-batch cannot be combined with --once or --monitor")
    if batch_mode and args.duration is not None:
        parser.error("--duration applies only to monitoring")
    if args.batch_size != 60:
        parser.error("--batch-size must be 60 for the anomaly detectors")
    # These combinations span different argument groups and need separate
    # checks. Reject them before allocating a client or starting any workers;
    # baseline mode performs discovery without the monitoring inventories.
    if args.once and args.duration is not None:
        parser.error("--once cannot be combined with --duration")
    if args.once and (args.include_processes or args.include_connections):
        parser.error("inventory options cannot be combined with --once")
    if args.once and args.top_processes is not None:
        parser.error("--top-processes cannot be combined with --once")
    # Diagnostics use logging's default stderr stream, keeping stdout available
    # for the dashboard or JSON lines. Quiet mode only suppresses event output.
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s: %(message)s",
    )
    try:
        # A configuration file is loaded only when explicitly supplied.
        # ClientConfig fills omitted fields with defaults and validates values.
        config = (
            ClientConfig.from_file(args.config) if args.config
            else ClientConfig()
        )
        # Record only explicitly requested overrides. An omitted CLI switch
        # must preserve the corresponding value from the configuration file.
        overrides = {}
        if args.server_host is not None:
            overrides["server_host"] = args.server_host
        if args.server_port is not None:
            overrides["server_port"] = args.server_port
        # Apply offline mode after the host override so it takes precedence
        # over both --server-host and a host loaded from the configuration.
        if args.offline:
            overrides["server_host"] = None
        if args.include_processes:
            overrides["monitor_processes"] = True
        if args.include_connections:
            overrides["monitor_connections"] = True
        # A requested list size also enables the ranking, including when the
        # configuration file disabled it. It does not enable full inventories.
        if args.top_processes is not None:
            overrides["monitor_network_processes"] = True
            overrides["network_process_limit"] = args.top_processes
        if args.no_network_processes:
            overrides["monitor_network_processes"] = False
        # ClientConfig is a frozen dataclass. replace() creates a new instance
        # and runs its validation again, checking the CLI overrides as well.
        config = replace(config, **overrides)
        # Duration belongs to this run rather than the stored configuration.
        # float parsing alone accepts NaN/Infinity, so check finiteness and
        # positivity before starting the client.
        if args.duration is not None:
            ClientConfig._number("duration", args.duration, positive=True)
    except (OSError, ValueError, TypeError) as exc:
        # Present file, JSON and validation failures as command-line errors.
        # argparse prints the reason and exits with status 2.
        parser.error(str(exc))
    if batch_mode:
        # Replay never creates a monitoring client or starts its collectors.
        # Printing takes precedence over any configured server destination.
        try:
            replay = None
            if args.replay is not None:
                with open(args.replay, encoding="utf-8") as replay_file:
                    replay = json.load(replay_file)
                if not isinstance(replay, list) or not replay:
                    raise ValueError("Replay file must contain a nonempty JSON array")
                if len(replay) % args.batch_size:
                    raise ValueError("Replay file must contain a multiple of 60 events")
            batches = iter_telemetry_batches(
                replay=replay, batch_size=args.batch_size,
            )
            try:
                for batch in batches:
                    if args.print_batch or args.offline:
                        if not args.quiet:
                            print_telemetry_batch(batch)
                    else:
                        result = send_telemetry_batch(
                            batch, server_host=config.server_host or "127.0.0.1",
                            server_port=config.server_port,
                        )
                        if not args.quiet:
                            if args.json:
                                print(json.dumps(result, allow_nan=False))
                            else:
                                print(f"Sent {len(batch)} telemetry events: {result}")
                    if replay is None:
                        break
            finally:
                batches.close()
        except KeyboardInterrupt:
            return 0
        except ConnectionError as exc:
            logging.getLogger(__name__).error("Batch delivery failed: %s", exc)
            return 1
        except (OSError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        return 0
    # Each sink accepts one MonitoringEvent. Reporters handle human-readable
    # output, while the two functions provide JSON and silent output modes.
    # The live reporter also handles terminals that require plain output.
    if args.quiet:
        sink = _discard_event
    elif args.json:
        sink = _write_json
    elif monitoring:
        sink = LiveConsoleReporter()
    else:
        sink = ConsoleReporter()
    # Construction supplies configuration and output; run() or run_baseline()
    # controls collection. Baseline mode avoids creating monitoring workers
    # and never starts HTTP delivery, even when a server host is configured.
    client = SANTClient(config, local_sink=sink)
    # Save only successfully installed handlers so partial setup can also be
    # unwound. Restoring them avoids changing the caller's signal behavior
    # when main() is invoked from another Python program or a test.
    old_handlers = {}

    def shutdown(signum: int, frame: object) -> None:
        # Python supplies both arguments through the signal-handler interface.
        # Request cooperative shutdown here; worker joins, queue draining and
        # terminal cleanup happen when control reaches the cleanup below.
        client.request_stop()

    try:
        if monitoring:
            _enable_console_interrupts()
        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.signal(signum, shutdown)
        if args.batch or (args.server_host is not None and not args.once and args.duration is None):
            # Batch mode: generate a 60-event telemetry batch and deliver it to the server.
            target_host = args.server_host or (config.server_host if config.server_host else "127.0.0.1")
            target_port = args.server_port or config.server_port or 8456
            batch = generate_telemetry_batch(
                client=client, host_name=args.host_name, count=args.batch_size
            )
            print(f"Generated telemetry batch of {len(batch)} events for host '{batch[0]['host']}'.")
            result = send_telemetry_batch(batch, server_host=target_host, server_port=target_port)
            print(f"Batch sent successfully! Server response: {result}")
            return 0

        if monitoring:
            # The client starts its sampling/inventory/output workers and
            # waits for the duration or a stop request. None runs indefinitely.
            client.run(duration=args.duration)
        else:
            # Discovery produces one local startup event, then returns.
            client.run_baseline()
    except KeyboardInterrupt:
        # An interrupt can also arrive as an exception. Use the same stop
        # request and let finally perform the shared cleanup.
        client.request_stop()
    finally:
        try:
            # stop() is idempotent: it also covers interrupted startup or a
            # client run method that already stopped itself before returning.
            client.stop()
        finally:
            # Reporter cleanup must still run if client cleanup raises. JSON
            # and discard sinks are functions without a close() method.
            close = getattr(sink, "close", None)
            try:
                if callable(close):
                    close()
            finally:
                # Restore the original handlers even if closing the reporter
                # fails; live reporter cleanup restores its terminal state.
                for signum, handler in old_handlers.items():
                    signal.signal(signum, handler)
    # A normal run, including a user-requested stop, exits successfully.
    return 0


if __name__ == "__main__":
    # Importing this module exposes the helpers without launching monitoring.
    # Direct execution passes main's return value to the operating system.
    raise SystemExit(main())
