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
from typing import Any, Dict, List, Union

from santlib import exceptions
from santlib.config import server_config

# ---------------------------------------------------------------------------
# Plugin Operating Modes
# ---------------------------------------------------------------------------
# In LEARNING mode, plugins update statistical baselines and do not emit alerts.
LEARNING: int = 0
# In DETECTING mode, statistical baselines are locked and alerts are triggered.
DETECTING: int = 1

# ---------------------------------------------------------------------------
# Plugin Response Multiplicity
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
    telemetry fields) and manages its operating lifecycle mode (`LEARNING` vs
    `DETECTING`).

    Attributes:
        name: Human-readable name of the plugin module.
        fields: List of client telemetry field names required for ingestion.
        version: Module version number or identifier.
        operating_mode: Current lifecycle mode (LEARNING=0 or DETECTING=1).
    """

    def __init__(
        self,
        name: str,
        fields: List[str],
        version: Union[float, str],
    ) -> None:
        """Initializes plugin metadata and sets initial mode to LEARNING.

        Args:
            name: Identifying name of the plugin (e.g. 'Compute Anomaly Detector').
            fields: List of required telemetry fields from SANT client events.
            version: Semantic or numeric version of the plugin module.
        """
        self.name: str = name
        self.fields: List[str] = fields
        self.version: Union[float, str] = version
        self.operating_mode: int = LEARNING
        self.kb_path = server_config.KNOWLEDGE_BASE_DIR_PATH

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
