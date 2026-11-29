"""Custom domain exceptions for the SANT framework.

This module defines the exception hierarchy used across SANT client, server,
and plugin subsystems for configuration loading, parameter validation,
plugin registration, and telemetry ingestion.
"""

from typing import Optional


class FileNotFoundError(Exception):
    """Raised when a required SANT configuration or data file cannot be found.

    Commonly raised during server startup when a knowledge
    base (KB) artifact does not exist at the configured filesystem path.
    A KB artifact is generally a serialized representation of a plugin
    (e.g. anomaly detection plug-ins) and these are generally per-host.

    Args:
        message: Optional human-readable description of the missing file or path.
    """

    def __init__(self, message: Optional[str] = None) -> None:
        """Initializes FileNotFoundError with an optional description message."""
        super().__init__(message or "The specified file or directory was not found.")


class InvalidArgumentError(Exception):
    """Raised when an invalid, out-of-range, or malformed argument is provided.

    Used across the framework to reject invalid runtime parameters, such as:
    * Unsupported operating mode identifiers in `plugin_base.set_operating_mode()`.
    * Non-numeric or out-of-bounds configuration settings in server/client configs.

    Args:
        message: Optional human-readable explanation of why the argument is invalid.
    """

    def __init__(self, message: Optional[str] = None) -> None:
        """Initializes InvalidArgumentError with an optional error message."""
        super().__init__(message or "An invalid argument or parameter value was provided.")


class UnimplementedModuleError(Exception):
    """Raised when an invoked module or plugin function is not implemented.

    Serves as a domain-specific indicator that an optional or expected module
    capability has not been provided by the current installation or plugin.

    Args:
        message: Optional message describing the unimplemented feature or module.
    """

    def __init__(self, message: Optional[str] = None) -> None:
        """Initializes UnimplementedModuleError with a default or custom message."""
        super().__init__(message or "Module function not implemented by module.")


class InvalidPluginError(Exception):
    """Raised when a plugin fails verification or registration checks.

    Raised by the SANT server during `prepare_plugins()` when a configured
    plugin module is missing mandatory metadata attributes, such as:
    * `SANT_MODULE_NAME`
    * `SANT_MODULE_VERSION`
    * `SANT_MODULE_RESPONSES`
    * `SANT_CLIENT_FIELDS`

    Args:
        message: Optional message identifying the invalid plugin and failure reason.
    """

    def __init__(self, message: Optional[str] = None) -> None:
        """Initializes InvalidPluginError with an optional error description."""
        super().__init__(message or "Plugin verification failed: missing mandatory attributes.")
