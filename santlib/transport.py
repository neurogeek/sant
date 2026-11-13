"""Small event transports with finite network timeouts and bounded retries."""

from __future__ import annotations

import http.client
import math
import sys
import time
from typing import TextIO

from santlib.events import MonitoringEvent


class TransportError(ConnectionError):
    """An event could not be delivered after the configured attempts."""


class _PermanentHttpError(TransportError):
    """A non-transient HTTP rejection will not improve by retrying."""


class LocalEventTransport:
    """Write JSON lines locally; never open a network connection."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = sys.stdout if stream is None else stream

    def send(self, event: MonitoringEvent) -> None:
        self.stream.write(event.serialize() + "\n")
        self.stream.flush()

    def close(self) -> None:
        """The output stream belongs to the caller and remains open."""


class HttpEventTransport:
    """Send POST /events directly to the configured HTTP server.

    Delivery uses at most ``max_attempts`` attempts. Failed events are not
    stored indefinitely. A lost response can cause duplicate delivery, so a
    production consumer should account for at-least-once delivery attempts.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8456,
        *,
        connect_timeout: float = 1.0,
        read_timeout: float = 1.0,
        max_attempts: int = 2,
        retry_backoff: float = 0.1,
    ) -> None:
        if (
            not isinstance(host, str) or not host
            or any(char in host for char in "/@?#")
            or any(char.isspace() or ord(char) < 32 for char in host)
        ):
            raise ValueError(
                "host must be a hostname or IP address without credentials"
            )
        if (
            isinstance(port, bool) or not isinstance(port, int)
            or not 1 <= port <= 65535
        ):
            raise ValueError("port must be between 1 and 65535")
        for name, value in (
            ("connect_timeout", connect_timeout),
            ("read_timeout", read_timeout),
            ("retry_backoff", retry_backoff),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if name != "retry_backoff" and value == 0:
                raise ValueError(f"{name} must be positive")
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int):
            raise ValueError("max_attempts must be a positive integer")
        if max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        self.host = host
        self.port = port
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.max_attempts = max_attempts
        self.retry_backoff = retry_backoff

    def send(self, event: MonitoringEvent) -> None:
        """Deliver one strict JSON envelope or raise ``TransportError``."""
        body = event.serialize().encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            connection = http.client.HTTPConnection(
                self.host, self.port, timeout=self.connect_timeout
            )
            try:
                connection.connect()
                if connection.sock is not None:
                    connection.sock.settimeout(self.read_timeout)
                connection.request(
                    "POST", "/events", body=body,
                    headers={
                        "Content-Type": "application/json; charset=utf-8",
                        "Accept": "application/json",
                        "Connection": "close",
                    },
                )
                response = connection.getresponse()
                response_body = response.read(65537)
                if len(response_body) > 65536:
                    raise TransportError("Server response exceeds 64 KiB")
                if not 200 <= response.status < 300:
                    message = f"Server returned HTTP {response.status}"
                    if (
                        response.status in {408, 429}
                        or 500 <= response.status < 600
                    ):
                        raise TransportError(message)
                    raise _PermanentHttpError(message)
                return
            except _PermanentHttpError as exc:
                last_error = exc
                break
            except (OSError, http.client.HTTPException, TransportError) as exc:
                last_error = exc
            finally:
                connection.close()
            if attempt + 1 < self.max_attempts and self.retry_backoff:
                time.sleep(self.retry_backoff)
        raise TransportError(
            f"Delivery failed after {attempt + 1} attempt(s): {last_error}"
        ) from last_error

    def close(self) -> None:
        """Connections are scoped to individual attempts and already closed."""
