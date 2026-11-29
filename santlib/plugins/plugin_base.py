"""Base plugin architecture and data contracts for SANT anomaly detectors.

This module defines the core base class `SANT_Plugin`, response container
`SANT_Plugin_Resp`, operating modes (`LEARNING` and `DETECTING`), and response
multiplicity constants (`SINGLE_RESPONSE` and `MULTIPLE_RESPONSES`) shared by
all SANT server-side anomaly detection plugins.

Plugin Operating Lifecycle:
1. Registration & Initialization:
   The plugin is loaded by the SANT server according to `server_config.py` and initialized
   with its name, required client telemetry fields and version.
2. LEARNING Mode:
   Telemetry batches are ingested to establish normal behavioral baselines.
   Detectors update statistical models and accumulate baseline score distributions
   without firing operational alerts.
3. DETECTING Mode:
   Learned models and thresholds are locked. Telemetry batches are evaluated
   against frozen baselines, and alerts are emitted when anomaly scores exceed
   the locked alert thresholds.

Response Multiplicity:
- SINGLE_RESPONSE:
  The plugin evaluates the batch holistically and emits exactly one `SANT_Plugin_Resp`
  per batch (e.g. system-wide compute metrics).
- MULTIPLE_RESPONSES:
  The plugin evaluates multiple distinct entities within the batch and emits a list
  of `SANT_Plugin_Resp` objects (e.g., individual process execution frequencies).
"""

from dataclasses import dataclass
import os
import pickle
import sys
from typing import Any, Dict, List, Optional, Union

from santlib import exceptions
from santlib.utils import LOG_ERROR


# ---------------------------------------------------------------------------
# Plugin Operating Mode.
# ---------------------------------------------------------------------------
# In LEARNING mode, plugins update statistical baselines and do not emit alerts.
LEARNING: int = 0
# In DETECTING mode, statistical baselines are locked and alerts are triggered.
DETECTING: int = 1

# ---------------------------------------------------------------------------
# Plugin Type.
# ---------------------------------------------------------------------------
# Global plugins maintain a single baseline across all client hosts.
GLOBAL: int = 0
# Host-specific plugins maintain independent baselines per client host.
HOST: int = 1


def plugin_type_to_string(plugin_type: Union[int, str]) -> str:
    """Converts a plugin type constant or identifier to human-readable string.

    Args:
        plugin_type: Integer constant (GLOBAL=0, HOST=1) or string ('GLOBAL', 'HOST').

    Returns:
        String representation ('GLOBAL' or 'HOST').

    Raises:
        exceptions.InvalidArgumentError: If plugin_type is unrecognized.
    """
    if plugin_type in (GLOBAL, "GLOBAL", "global"):
        return "GLOBAL"
    if plugin_type in (HOST, "HOST", "host"):
        return "HOST"
    raise exceptions.InvalidArgumentError(
        f"Plugin type {plugin_type} not found in plugin_base.plugin_type_to_string"
    )

# ---------------------------------------------------------------------------
# Plugin Response Types.
# ---------------------------------------------------------------------------
# Plugin emits a single aggregated SANT_Plugin_Resp per ingested batch.
SINGLE_RESPONSE: int = 0
# Plugin emits a list of multiple SANT_Plugin_Resp objects per ingested batch.
MULTIPLE_RESPONSES: int = 1


def operating_mode_to_string(operating_mode: int) -> str:
    """Converts an integer operating mode to a human-readable string.

    Args:
        operating_mode: Integer operating mode (LEARNING=0 or DETECTING=1).

    Returns:
        String representation ('LEARNING' or 'DETECTING').

    Raises:
        exceptions.InvalidArgumentError: If operating_mode is not a valid mode.
    """
    if operating_mode == LEARNING:
        return "LEARNING"
    if operating_mode == DETECTING:
        return "DETECTING"
    raise exceptions.InvalidArgumentError(
        f"Mode {operating_mode} not found in plugin_base.operating_mode_to_string"
    )


@dataclass
class SANT_Plugin_Resp:
    """Standardized response data structure returned by SANT plugin detectors.

    Encapsulates the anomaly evaluation result for a batch or discrete entity,
    including the active lifecycle mode, boolean alert decision, raw anomaly
    score, applicable decision threshold, and root-cause attribution.

    Attributes:
        status: Operating mode during evaluation (LEARNING=0 or DETECTING=1).
        alert: True if an anomaly was detected exceeding the threshold in DETECTING mode.
        anomaly_score: Continuous anomaly score, scaled into [0.0, 1.0].
        threshold: The decision threshold applied to trigger an alert.
        culprit: Identifier of the metric, process, or feature causing the anomaly.
    """

    status: int = LEARNING
    alert: bool = False
    anomaly_score: float = 0.0
    threshold: float = 0.0
    culprit: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the plugin response into a JSON-compatible dictionary.

        Returns:
            Dictionary containing 'status', 'alert', 'anomaly_score',
            'threshold', and 'culprit'.
        """
        return {
            "status": self.status,
            "alert": self.alert,
            "anomaly_score": self.anomaly_score,
            "threshold": self.threshold,
            "culprit": self.culprit,
        }


class SANT_Plugin:
    """Base class for all SANT server-side anomaly detection plugins.

    Plugins derive from this class to participate in the SANT telemetry ingestion
    lifecycle. Each plugin declares its metadata (name, version, required client
    telemetry fields, scope/type), manages its operating lifecycle mode (`LEARNING`
    vs `DETECTING`), associates with an optional target `host_name`, and supports
    checkpoint serialization to and from disk.

    Attributes:
        name: Human-readable name of the plugin module.
        fields: List of client telemetry field names required for ingestion.
        version: Module version number or identifier.
        host_name: Identifier of the target host (for HOST-type plugins), or None.
        plugin_type: Scope identifier (GLOBAL=0 or HOST=1).
        operating_mode: Current lifecycle mode (LEARNING=0 or DETECTING=1).
        kb_path: Base directory path for knowledge base artifacts and checkpoints.
    """

    def __init__(
        self,
        name: str,
        fields: List[str],
        version: Union[float, str],
        host_name: Optional[str] = None,
        plugin_type: Optional[int] = None,
    ) -> None:
        """Initializes plugin metadata, host scope, and sets initial mode to LEARNING.

        Args:
            name: Identifying name of the plugin (e.g. 'Compute Anomaly Detector').
            fields: List of required telemetry fields from SANT client events.
            version: Semantic or numeric version of the plugin module.
            host_name: Optional host identifier for host-specific plugins.
            plugin_type: Optional plugin type override (defaults to module's SANT_PLUGIN_TYPE).
        """
        self.name: str = name
        self.fields: List[str] = fields
        self.version: Union[float, str] = version

        # Resolve plugin type: explicit argument, or module's SANT_PLUGIN_TYPE, defaulting to HOST.
        if plugin_type is not None:
            self.plugin_type: int = plugin_type
        else:
            mod = sys.modules.get(self.__class__.__module__)
            self.plugin_type: int = getattr(mod, "SANT_PLUGIN_TYPE", HOST)

        if self.plugin_type == HOST and not host_name:
            raise exceptions.InvalidArgumentError(
                f"Plugin '{self.name}' is of HOST type and requires a valid 'host_name'."
            )

        self.host_name: Optional[str] = host_name
        self.operating_mode: int = LEARNING
        try:
            from santlib.config import server_config
            self.kb_path: str = getattr(server_config, "KNOWLEDGE_BASE_DIR_PATH", "config/KB")
        except Exception:
            self.kb_path: str = "config/KB"

    @property
    def plug_name(self) -> str:
        """Normalized plugin name used in filesystem directory paths."""
        if hasattr(self, "_plug_name") and self._plug_name:
            return self._plug_name
        return self.name.lower().replace(" ", "_")

    @plug_name.setter
    def plug_name(self, value: str) -> None:
        self._plug_name = value

    def get_name(self) -> str:
        """Returns the identifying name of the plugin.

        Returns:
            Plugin name as a string.
        """
        return self.name

    def get_fields(self) -> List[str]:
        """Returns the list of client telemetry fields required by this plugin.

        Returns:
            List of telemetry field name strings.
        """
        return self.fields

    def get_version(self) -> Union[float, str]:
        """Returns the version identifier of the plugin.

        Returns:
            Plugin version number or string.
        """
        return self.version

    def get_host_name(self) -> Optional[str]:
        """Returns the host name associated with this plugin instance.

        Returns:
            Host name string, or None if host-agnostic / not specified.
        """
        return self.host_name

    def set_host_name(self, host_name: Optional[str]) -> None:
        """Sets or updates the host name associated with this plugin instance.

        Args:
            host_name: Host name identifier or None.

        Raises:
            exceptions.InvalidArgumentError: If plugin is of HOST type and host_name is empty/None.
        """
        if self.plugin_type == HOST and not host_name:
            raise exceptions.InvalidArgumentError(
                f"Plugin '{self.name}' is of HOST type and requires a valid 'host_name'."
            )
        self.host_name = host_name

    def get_plugin_type(self) -> int:
        """Returns the plugin type (GLOBAL=0 or HOST=1).

        Returns:
            Integer constant representing the plugin type.
        """
        return self.plugin_type

    def set_plugin_type(self, plugin_type: int) -> None:
        """Sets or updates the plugin type.

        Args:
            plugin_type: Target plugin type (GLOBAL or HOST).

        Raises:
            exceptions.InvalidArgumentError: If plugin_type is unrecognized, or if
                setting to HOST without a valid host_name.
        """
        if plugin_type not in (GLOBAL, HOST):
            raise exceptions.InvalidArgumentError(f"Invalid plugin type: {plugin_type}")
        if plugin_type == HOST and not self.host_name:
            raise exceptions.InvalidArgumentError(
                f"Cannot set plugin '{self.name}' to HOST type without a valid 'host_name'."
            )
        self.plugin_type = plugin_type



    def get_operating_mode(self) -> int:
        """Returns the current operating lifecycle mode of the plugin.

        Returns:
            Integer mode: LEARNING or DETECTING.
        """
        return self.operating_mode

    def set_operating_mode(self, operating_mode: int) -> None:
        """Updates the operating lifecycle mode of the plugin.

        Args:
            operating_mode: Target mode (LEARNING or DETECTING).

        Raises:
            exceptions.InvalidArgumentError: If operating_mode is not recognized.
        """
        if operating_mode in (LEARNING, DETECTING):
            self.operating_mode = operating_mode
        else:
            raise exceptions.InvalidArgumentError(
                f"Invalid operating mode: {operating_mode} for plugin {self.name}:{self.version}"
            )

    def get_scope_dir(self) -> str:
        """Returns the subdirectory name based on plugin type ('global' or host name).

        Returns:
            'global' if plugin_type is GLOBAL; otherwise host_name.
        """
        if self.plugin_type == GLOBAL:
            return "global"
        return self.host_name

    def get_checkpoint_dir(self) -> str:
        """Returns the directory path for storing plugin checkpoints.

        Pattern: <self.kb_path>/<plug_name>/<'global' or host>

        Returns:
            Directory path string.
        """
        return os.path.join(self.kb_path, self.plug_name, self.get_scope_dir())


    def get_checkpoint_path(self) -> str:
        """Returns the full filesystem path for the plugin checkpoint file.

        Pattern: <self.kb_path>/<plug_name>/<'global' or host>/model_<version>.ckpt

        Returns:
            Filesystem path string.
        """
        return os.path.join(self.get_checkpoint_dir(), f"model_{self.version}.ckpt")

    def _extract_version_from_path(self, path: str) -> Optional[str]:
        """Extracts the model version string from a checkpoint file path, if present.

        Args:
            path: Filesystem path to the checkpoint file.

        Returns:
            Extracted version string, or None if filename does not match model_<version>.ckpt.
        """
        filename = os.path.basename(path)
        if filename.startswith("model_") and filename.endswith(".ckpt"):
            return filename[len("model_") : -len(".ckpt")]
        return None

    def get_existing_checkpoint_path(self) -> Optional[str]:
        """Returns the checkpoint file path matching the live plugin version if it exists.

        Returns:
            Filesystem path to the matching checkpoint file, or None if it does not exist.
        """
        exact_path = self.get_checkpoint_path()
        if os.path.exists(exact_path):
            return exact_path
        return None

    def has_checkpoint(self) -> bool:
        """Checks whether a serialized checkpoint file exists for this plugin.

        Strictly checks for a checkpoint file matching the current plugin version.
        No fallback to checkpoints of different versions is performed.

        Returns:
            True if a matching checkpoint file exists on disk, False otherwise.
        """
        target_path = self.get_checkpoint_path()
        if os.path.exists(target_path):
            return True

        # Check if checkpoints for other versions exist to warn that no fallback is applied.
        ckpt_dir = self.get_checkpoint_dir()
        if os.path.exists(ckpt_dir):
            other_ckpts = [f for f in os.listdir(ckpt_dir) if f.endswith(".ckpt")]
            if other_ckpts:
                LOG_ERROR(
                    f"Warning: Checkpoint for live plugin '{self.name}' version '{self.version}' "
                    f"not found at '{target_path}'. Existing checkpoints {other_ckpts} "
                    f"will not be used as fallback."
                )
        return False

    def save_checkpoint(self, path: Optional[str] = None) -> str:
        """Serializes and saves the plugin's state to disk.

        Checkpoints are saved with the version in the filename
        (e.g., model_<version>.ckpt).

        Args:
            path: Optional custom filesystem path override. If None, saves to
                standard checkpoint path:
                `<self.kb_path>/<plug_name>/<'global' or host>/model_<version>.ckpt`.

        Returns:
            The filepath where the checkpoint was written.
        """
        target_path = path or self.get_checkpoint_path()
        target_dir = os.path.dirname(target_path)
        if target_dir:
            os.makedirs(target_dir, exist_ok=True)
        with open(target_path, "wb") as f:
            pickle.dump(self, f)
        return target_path

    def load_checkpoint(self, path: Optional[str] = None) -> "SANT_Plugin":
        """Loads and restores plugin state from a serialized checkpoint on disk.

        Strictly loads from the checkpoint path matching the live plugin version,
        or the explicitly provided path. No fallback to other versions is performed.
        If the version in the file path does not match the live plugin version,
        a warning is shown.

        Args:
            path: Optional filesystem path override. If omitted, defaults to
                the exact version checkpoint path get_checkpoint_path().

        Returns:
            The plugin instance with loaded state.

        Raises:
            exceptions.FileNotFoundError: If checkpoint file does not exist.
        """
        current_version = self.version
        target_path = path or self.get_checkpoint_path()

        # Verify whether the file path version matches the live plugin version.
        path_version = self._extract_version_from_path(target_path)
        if path_version is not None and str(path_version) != str(self.version):
            LOG_ERROR(
                f"Warning: Checkpoint file path version '{path_version}' "
                f"does not match live plugin version '{self.version}' for '{self.name}'. "
                f"No fallback will be applied."
            )

        if not os.path.exists(target_path):
            # Warn if other version checkpoints exist in the directory with no fallback.
            ckpt_dir = self.get_checkpoint_dir()
            if os.path.exists(ckpt_dir):
                other_ckpts = [f for f in os.listdir(ckpt_dir) if f.endswith(".ckpt")]
                if other_ckpts:
                    LOG_ERROR(
                        f"Warning: No checkpoint matching live plugin version '{self.version}' "
                        f"found at '{target_path}'. Existing checkpoints {other_ckpts} "
                        f"will not be used as fallback."
                    )
            raise exceptions.FileNotFoundError(f"Checkpoint file not found: {target_path}")

        with open(target_path, "rb") as f:
            loaded = pickle.load(f)

        checkpoint_version = getattr(loaded, "version", None) if isinstance(loaded, SANT_Plugin) else (
            loaded.get("version") if isinstance(loaded, dict) else None
        )

        if checkpoint_version is not None and str(checkpoint_version) != str(self.version):
            LOG_ERROR(
                f"Warning: Serialized checkpoint version '{checkpoint_version}' "
                f"does not match live plugin version '{self.version}'."
            )

        if isinstance(loaded, SANT_Plugin):
            self.__dict__.update(loaded.__dict__)
        elif isinstance(loaded, dict):
            self.__dict__.update(loaded)

        # If checkpoint version differs from live plugin version, override version and reset mode to LEARNING.
        if checkpoint_version is not None and str(checkpoint_version) != str(self.version):
            self.version = current_version
            self.set_operating_mode(LEARNING)

        return self

    def ingest_batch(self, batch: Any) -> Any:
        """Ingests a telemetry batch and returns anomaly detection response(s).

        Concrete subclasses must implement this method to evaluate telemetry.

        Args:
            batch: Telemetry data batch (dict or list of event dicts).

        Returns:
            SANT_Plugin_Resp instance or list of SANT_Plugin_Resp instances.

        Raises:
            NotImplementedError: If not overridden by a concrete subclass.
        """
        raise NotImplementedError(
            f"Plugin {self.name} must implement the ingest_batch method."
        )

