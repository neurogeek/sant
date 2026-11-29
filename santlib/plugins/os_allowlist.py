"""SANT OS Allowlist Detector Plugin.

This plugin validates host operating system metadata within telemetry data
streams and enforces an allowlist of authorized OS environments based on:
    * OS Name (e.g., 'Darwin', 'Linux', 'Windows')
    * OS Version (e.g., '24.1.0', '6.6.0', '10.0.22631')
    * Architecture (e.g., 'arm64', 'x86_64', 'aarch64')

Operating Lifecycle:
- This plugin is 'static', operating in DETECTING mode with an allowlist loaded
  from the knowledge base at:
      os.path.sep.join([self.kb_path, "os_allowlist_detector", "allowlist.txt"])
- In DETECTING mode:
  Verifies that observed OS metadata is valid and exists within the allowlist.
  Any unknown, missing, or malformed OS specification immediately triggers an
  alert with anomaly score 1.0, threshold 1.0, and the culprit set to the
  concatenation of name, version, and architecture joined by '|'.
"""

import os
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from santlib import exceptions
from santlib.plugins import plugin_base

# ---------------------------------------------------------------------------
# SANT Plugin Metadata
# ---------------------------------------------------------------------------
SANT_MODULE_NAME: str = "OS Allowlist Detector"
SANT_MODULE_VERSION: float = 1.0
SANT_CLIENT_FIELDS: List[str] = ["os"]

# Emits a single aggregated response per batch
SANT_MODULE_RESPONSES: int = plugin_base.SINGLE_RESPONSE
SANT_PLUGIN_TYPE: int = plugin_base.GLOBAL

# Alert threshold for allowlist violations (0.0 or 1.0).
ALERT_THRESHOLD: float = 1.0

# Default knowledge base subfolder and allowlist filename.
DEFAULT_KB_DIR_NAME: str = "os_allowlist_detector"
DEFAULT_ALLOWLIST_FILENAME: str = "allowlist.txt"


class OSAllowlistDetector(plugin_base.SANT_Plugin):
    """Detects unauthorized operating systems or invalid OS telemetry metadata.

    Attributes:
        name: Identifying plugin name.
        fields: Required client telemetry fields (['os']).
        version: Plugin version number.
        operating_mode: Lifecycle mode (DETECTING=1).
        allowlist: Set of authorized 'name|version|architecture' strings.
        allowlist_file_path: Filesystem path to the allowlist.txt file.
    """

    def __init__(
        self,
        allowlist_file_path: Optional[str] = None,
        host_name: Optional[str] = None,
    ) -> None:
        """Initializes the OS Allowlist Detector and loads the allowlist from KB storage.

        Args:
            allowlist_file_path: Optional override path for the allowlist file.
                If None, defaults to os.path.sep.join([self.kb_path, 'os_allowlist_detector', 'allowlist.txt']).
            host_name: Ignored for global plugins (retained for SANT_Plugin API compliance).
        """
        super().__init__(
            name=SANT_MODULE_NAME,
            fields=SANT_CLIENT_FIELDS,
            version=SANT_MODULE_VERSION,
            host_name=host_name,
        )
        # This plug-in is 'static', meaning that it doesn't have a LEARNING mode and that
        # it is provided with a pre-defined list of allowed values.
        self.operating_mode = plugin_base.DETECTING
        self.allowlist: Set[str] = set()

        self.allowlist_file_path: str = allowlist_file_path or os.path.sep.join(
            [self.kb_path, DEFAULT_KB_DIR_NAME, DEFAULT_ALLOWLIST_FILENAME]
        )
        self.load_allowlist(self.allowlist_file_path)
    
    def set_operating_mode(self, mode: str):
        # Override this method to not allow changing the mode for this plug-in.
        pass

    def load_allowlist(self, file_path: Optional[str] = None) -> Set[str]:
        """Reads and populates the allowlist from a file.

        Args:
            file_path: Path to the allowlist file. Defaults to self.allowlist_file_path.

        Returns:
            Set of authorized 'name|version|architecture' strings.

        Raises:
            exceptions.FileNotFoundError: If the allowlist file does not exist.
        """
        target_path = file_path or self.allowlist_file_path
        if not os.path.exists(target_path):
            raise exceptions.FileNotFoundError(
                f"OS allowlist file not found at: {target_path}"
            )

        with open(target_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                self.add_allowed_os(line)

        return self.allowlist

    def add_allowed_os(
        self, entry: Union[Tuple[str, str, str], str, Dict[str, str], List[str]]
    ) -> None:
        """Registers an authorized OS environment in the allowlist.

        Args:
            entry: OS specification as a (name, version, arch) tuple/list,
                dict with 'name', 'version', 'architecture', or 'name|version|arch' string.

        Raises:
            exceptions.InvalidArgumentError: If entry format is invalid or missing fields.
        """
        formatted = self._format_os_entry(entry)
        self.allowlist.add(formatted)

    def remove_allowed_os(
        self, entry: Union[Tuple[str, str, str], str, Dict[str, str], List[str]]
    ) -> None:
        """Removes an OS specification from the allowlist.

        Args:
            entry: OS specification to remove.
        """
        formatted = self._format_os_entry(entry)
        self.allowlist.discard(formatted)

    def get_allowlist(self) -> Set[str]:
        """Returns a copy of the active allowlist set.

        Returns:
            Set of authorized 'name|version|architecture' strings.
        """
        return set(self.allowlist)

    def is_os_allowed(self, name: str, version: str, architecture: str) -> bool:
        """Checks if a given OS combination is registered in the allowlist.

        Args:
            name: OS platform name (e.g. 'Linux').
            version: OS kernel or release version (e.g. '6.6.0').
            architecture: Machine architecture (e.g. 'x86_64').

        Returns:
            True if authorized, False otherwise.
        """
        key = f"{name}|{version}|{architecture}"
        return key in self.allowlist

    def validate_os_data(
        self, os_data: Any
    ) -> Tuple[bool, str, str, str]:
        """Validates that OS metadata is present, well-formed, and non-empty.

        Args:
            os_data: Raw OS metadata dictionary to inspect.

        Returns:
            Tuple of (is_valid, name, version, architecture).
            If invalid, missing fields are represented as 'None' or empty strings.
        """
        if not isinstance(os_data, dict):
            return False, "None", "None", "None"

        name = os_data.get("name")
        version = os_data.get("version")
        architecture = os_data.get("architecture")

        # Validate that all three fields are non-None and non-empty strings.
        is_valid = bool(
            isinstance(name, str) and name.strip() and
            isinstance(version, str) and version.strip() and
            isinstance(architecture, str) and architecture.strip()
        )

        name_str = str(name) if name is not None else "None"
        version_str = str(version) if version is not None else "None"
        arch_str = str(architecture) if architecture is not None else "None"

        return is_valid, name_str, version_str, arch_str

    def ingest_batch(
        self, batch: Union[Dict[str, Any], List[Dict[str, Any]]]
    ) -> plugin_base.SANT_Plugin_Resp:
        """Ingests a telemetry batch, validates OS metadata, and checks allowlist.

        Verifies that OS metadata is valid and present in the allowlist.
        If invalid or unlisted, immediately emits an alert with:
        * alert = True
        * anomaly_score = 1.0
        * threshold = 1.0
        * culprit = f"{name}|{version}|{architecture}"

        Args:
            batch: Telemetry payload as a single event dict or list of event dicts.

        Returns:
            SANT_Plugin_Resp object indicating status, alert flag, and culprit.

        Raises:
            exceptions.InvalidArgumentError: If batch format is completely invalid.
        """
        if not isinstance(batch, (dict, list)):
            raise exceptions.InvalidArgumentError(
                f"{self.name} expects a dictionary or list of event dicts, got {type(batch).__name__}."
            )

        events: List[Dict[str, Any]] = [batch] if isinstance(batch, dict) else batch

        if not events:
            raise exceptions.InvalidArgumentError(f"{self.name} received an empty batch.")

        for event in events:
            if not isinstance(event, dict):
                raise exceptions.InvalidArgumentError(
                    f"{self.name} expects events to be dictionaries."
                )

            # Extract OS data from event (supports direct discovery dict or wrapped 'os' key).
            os_data = event.get("os", event) if "os" in event else (
                event if all(k in event for k in ("name", "version", "architecture")) else None
            )

            if os_data is None:
                # Missing required 'os' telemetry data.
                culprit = "None|None|None"
                return plugin_base.SANT_Plugin_Resp(
                    status=self.operating_mode,
                    alert=True,
                    anomaly_score=1.0,
                    threshold=ALERT_THRESHOLD,
                    culprit=culprit,
                )

            is_valid, name, version, arch = self.validate_os_data(os_data)
            culprit = f"{name}|{version}|{arch}"

            # DETECTING mode: must be valid AND present in allowlist.
            if not is_valid or culprit not in self.allowlist:
                return plugin_base.SANT_Plugin_Resp(
                    status=self.operating_mode,
                    alert=True,
                    anomaly_score=1.0,
                    threshold=ALERT_THRESHOLD,
                    culprit=culprit,
                )

        # All events in the batch passed validation and allowlist checks.
        return plugin_base.SANT_Plugin_Resp(
            status=self.get_operating_mode(),
            alert=False,
            anomaly_score=0.0,
            threshold=ALERT_THRESHOLD,
            culprit="",
        )

    def _format_os_entry(
        self, entry: Union[Tuple[str, str, str], str, Dict[str, str], List[str]]
    ) -> str:
        """Normalizes an OS specification into a 'name|version|architecture' string."""
        if isinstance(entry, str):
            parts = [p.strip() for p in entry.split("|")]
            if len(parts) == 3 and all(parts):
                return "|".join(parts)
            raise exceptions.InvalidArgumentError(
                f"OS allowlist string must have format 'name|version|architecture', got '{entry}'."
            )
        elif isinstance(entry, (tuple, list)):
            if len(entry) == 3 and all(isinstance(x, str) and x.strip() for x in entry):
                return f"{entry[0].strip()}|{entry[1].strip()}|{entry[2].strip()}"
            raise exceptions.InvalidArgumentError(
                f"OS allowlist tuple/list must contain 3 non-empty strings: (name, version, architecture), got {entry}."
            )
        elif isinstance(entry, dict):
            if all(k in entry and isinstance(entry[k], str) and entry[k].strip() for k in ("name", "version", "architecture")):
                return f"{entry['name'].strip()}|{entry['version'].strip()}|{entry['architecture'].strip()}"
            raise exceptions.InvalidArgumentError(
                f"OS allowlist dict must contain non-empty 'name', 'version', and 'architecture' keys, got {entry}."
            )
        else:
            raise exceptions.InvalidArgumentError(
                f"Unsupported allowlist entry format: {type(entry).__name__}."
            )
