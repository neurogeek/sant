"""Unit tests for the SANT base plugin architecture (santlib.plugins.plugin_base).

This test suite validates the core abstractions and contracts defined in `plugin_base.py`:
1. Operating Mode Helpers:
   - Validates bidirectional mapping between integer modes (`LEARNING`, `DETECTING`)
     and human-readable string representations.
   - Ensures invalid mode inputs raise `exceptions.InvalidArgumentError`.
2. Telemetry Response Dataclass (`SANT_Plugin_Resp`):
   - Confirms good defaults for newly instantiated response objects.
   - Verifies dictionary serialization (`to_dict()`) conforming to the JSON wire protocol.
3. Base Plugin Interface (`SANT_Plugin`):
   - Verifies metadata accessors (`get_name`, `get_fields`, `get_version`).
   - Validates lifecycle mode transitions (`LEARNING` -> `DETECTING`) and rejects invalid modes.
   - Confirms abstract `ingest_batch()` raises `NotImplementedError` when called on the base class.
"""

import os

import pytest

from santlib import exceptions
from santlib.plugins import plugin_base


class TestPluginBase:
    """Test suite covering SANT plugin base classes, response contracts, and lifecycle modes."""

    def test_operating_mode_to_string(self):
        """Validates conversion of integer operating modes to string representations.

        Verifies that:
        - `LEARNING` maps to 'LEARNING'.
        - `DETECTING` maps to 'DETECTING'.
        - Unrecognized integer values raise `exceptions.InvalidArgumentError`.
        """
        # Verify valid operating mode conversions.
        assert (
            plugin_base.operating_mode_to_string(plugin_base.LEARNING) == "LEARNING"
        ), "LEARNING mode constant must map to string 'LEARNING'."
        assert (
            plugin_base.operating_mode_to_string(plugin_base.DETECTING) == "DETECTING"
        ), "DETECTING mode constant must map to string 'DETECTING'."

        # Verify invalid operating mode raises an InvalidArgumentError.
        with pytest.raises(exceptions.InvalidArgumentError):
            plugin_base.operating_mode_to_string(99)

    def test_plugin_type_metadata_and_helper(self):
        """Validates plugin type constants (GLOBAL, HOST) and conversion helper.

        Verifies that:
        - GLOBAL equals 0.
        - HOST equals 1.
        - plugin_type_to_string returns correct string for both int and str inputs.
        - Invalid plugin type raises exceptions.InvalidArgumentError.
        """
        assert plugin_base.GLOBAL == 0
        assert plugin_base.HOST == 1

        assert plugin_base.plugin_type_to_string(plugin_base.GLOBAL) == "GLOBAL"
        assert plugin_base.plugin_type_to_string(plugin_base.HOST) == "HOST"
        assert plugin_base.plugin_type_to_string("GLOBAL") == "GLOBAL"
        assert plugin_base.plugin_type_to_string("host") == "HOST"

        with pytest.raises(exceptions.InvalidArgumentError):
            plugin_base.plugin_type_to_string(99)

    def test_plugin_resp_defaults_and_serialization(self):
        """Validates default attribute values and dictionary serialization of SANT_Plugin_Resp.

        Verifies that:
        * A default response instance starts in LEARNING mode without alerts.
        * Anomaly score and threshold default to 0.0, and culprit defaults to empty string.
        * `to_dict()` outputs the exact dictionary schema required for wire transmission.
        """
        # Initialize a default response object.
        resp = plugin_base.SANT_Plugin_Resp()

        # Check default field values.
        assert resp.status == plugin_base.LEARNING, "Default status should be LEARNING."
        assert resp.alert is False, "Default response should not trigger an alert."
        assert resp.anomaly_score == 0.0, "Default anomaly score should be 0.0."
        assert resp.threshold == 0.0, "Default threshold should be 0.0."
        assert resp.culprit == "", "Default culprit should be empty string."

        # Verify dictionary serialization for wire transmission.
        expected_dict = {
            "status": plugin_base.LEARNING,
            "alert": False,
            "anomaly_score": 0.0,
            "threshold": 0.0,
            "culprit": "",
        }
        assert (
            resp.to_dict() == expected_dict
        ), "Serialized dictionary must match the expected wire protocol format."

    def test_sant_plugin_base_class(self):
        """Validates metadata accessors, lifecycle transitions, and abstract contracts of SANT_Plugin.

        Verifies that:
        * Name, fields, version, host_name, and plugin_type metadata are preserved and accessible.
        * Initial operating mode is always LEARNING.
        * Mode transitions via `set_operating_mode()` correctly update the internal state.
        * Unsupported modes raise `exceptions.InvalidArgumentError`.
        * Calling `ingest_batch()` directly on the base class raises `NotImplementedError`.
        """
        plugin_name = "TestComputeDetector"
        required_fields = ["timestamp", "cpu", "memory"]
        plugin_version = 1.0

        # Instantiate with host_name and default HOST plugin_type.
        plugin = plugin_base.SANT_Plugin(
            name=plugin_name,
            fields=required_fields,
            version=plugin_version,
            host_name="web-server-01",
        )

        # Validate metadata accessors.
        assert plugin.get_name() == plugin_name
        assert plugin.get_fields() == required_fields
        assert plugin.get_version() == plugin_version
        assert plugin.get_host_name() == "web-server-01"
        assert plugin.plugin_type == plugin_base.HOST
        assert plugin.get_plugin_type() == plugin_base.HOST
        assert plugin.get_operating_mode() == plugin_base.LEARNING

        # Update host_name and plugin_type.
        plugin.set_host_name("db-server-02")
        assert plugin.get_host_name() == "db-server-02"
        plugin.set_plugin_type(plugin_base.GLOBAL)
        assert plugin.get_plugin_type() == plugin_base.GLOBAL
        assert plugin.plugin_type == plugin_base.GLOBAL

        # Invalid plugin_type raises InvalidArgumentError.
        with pytest.raises(exceptions.InvalidArgumentError):
            plugin.set_plugin_type(999)

        # Updating host_name to empty on HOST plugin raises InvalidArgumentError.
        plugin.set_plugin_type(plugin_base.HOST)
        with pytest.raises(exceptions.InvalidArgumentError):
            plugin.set_host_name("")

        # Instantiating HOST plugin without host_name raises InvalidArgumentError.
        with pytest.raises(exceptions.InvalidArgumentError):
            plugin_base.SANT_Plugin(
                name="HostDetectorNoHost",
                fields=["cpu"],
                version=1.0,
                host_name=None,
                plugin_type=plugin_base.HOST,
            )

        # Test valid lifecycle transition to DETECTING mode.
        plugin.set_operating_mode(plugin_base.DETECTING)
        assert plugin.get_operating_mode() == plugin_base.DETECTING

        # Test invalid mode transition raises InvalidArgumentError.
        with pytest.raises(exceptions.InvalidArgumentError):
            plugin.set_operating_mode(999)

        # Verify abstract method enforcement on base class.
        with pytest.raises(NotImplementedError):
            plugin.ingest_batch({})

    def test_checkpoint_paths_and_directory_structure(self):
        """Validates checkpoint path generation for both HOST and GLOBAL plugins.

        Directory pattern: <self.kb_path>/<plug_name>/<'global' or host>/model_<version>.ckpt
        """
        # 1. Host plugin with explicit host_name.
        host_plugin = plugin_base.SANT_Plugin(
            name="Compute Anomaly Detector",
            fields=["cpu"],
            version=1.0,
            host_name="agent-node-01",
            plugin_type=plugin_base.HOST,
        )
        assert host_plugin.plug_name == "compute_anomaly_detector"
        assert host_plugin.get_scope_dir() == "agent-node-01"
        expected_host_path = os.path.join(
            host_plugin.kb_path, "compute_anomaly_detector", "agent-node-01", "model_1.0.ckpt"
        )
        assert host_plugin.get_checkpoint_path() == expected_host_path

        # 2. Host plugin without host_name must raise InvalidArgumentError.
        with pytest.raises(exceptions.InvalidArgumentError):
            plugin_base.SANT_Plugin(
                name="Process Allowlist Detector",
                fields=["process_list"],
                version="2.0",
                host_name=None,
                plugin_type=plugin_base.HOST,
            )

        # 3. Global plugin (always 'global' scope, host_name optional).
        global_plugin_no_host = plugin_base.SANT_Plugin(
            name="OS Allowlist Detector",
            fields=["os"],
            version=1.0,
            host_name=None,
            plugin_type=plugin_base.GLOBAL,
        )
        assert global_plugin_no_host.get_scope_dir() == "global"
        expected_global_no_host = os.path.join(
            global_plugin_no_host.kb_path, "os_allowlist_detector", "global", "model_1.0.ckpt"
        )
        assert global_plugin_no_host.get_checkpoint_path() == expected_global_no_host

        # 4. Global plugin ignores provided host_name for scope.
        global_plugin = plugin_base.SANT_Plugin(
            name="OS Allowlist Detector",
            fields=["os"],
            version=1.5,
            host_name="ignored-node",
            plugin_type=plugin_base.GLOBAL,
        )
        assert global_plugin.get_scope_dir() == "global"
        expected_global_path = os.path.join(
            global_plugin.kb_path, "os_allowlist_detector", "global", "model_1.5.ckpt"
        )
        assert global_plugin.get_checkpoint_path() == expected_global_path

    def test_checkpoint_save_and_load(self, tmp_path):
        """Validates serialization to and deserialization from disk checkpoints."""
        temp_dir = str(tmp_path)
        plugin = plugin_base.SANT_Plugin(
            name="Custom Detector",
            fields=["field1"],
            version=1.0,
            host_name="host-abc",
            plugin_type=plugin_base.HOST,
        )
        plugin.kb_path = temp_dir
        plugin.set_operating_mode(plugin_base.DETECTING)
        plugin.custom_state = {"learned_count": 42}

        # Save checkpoint.
        saved_path = plugin.save_checkpoint()
        assert os.path.exists(saved_path)
        expected_path = os.path.join(temp_dir, "custom_detector", "host-abc", "model_1.0.ckpt")
        assert saved_path == expected_path

        # Test loading into a new instance.
        fresh_plugin = plugin_base.SANT_Plugin(
            name="Custom Detector",
            fields=["field1"],
            version=1.0,
            host_name="host-abc",
            plugin_type=plugin_base.HOST,
        )
        fresh_plugin.kb_path = temp_dir
        assert fresh_plugin.get_operating_mode() == plugin_base.LEARNING

        # Restore from checkpoint.
        restored = fresh_plugin.load_checkpoint()
        assert restored.get_operating_mode() == plugin_base.DETECTING
        assert getattr(restored, "custom_state", None) == {"learned_count": 42}

        # Test explicit path override for save and load.
        alt_path = os.path.join(temp_dir, "alt_model.ckpt")
        written_path = plugin.save_checkpoint(alt_path)
        assert written_path == alt_path
        assert os.path.exists(alt_path)

        fresh_plugin2 = plugin_base.SANT_Plugin(
            name="Custom Detector",
            fields=["field1"],
            version=1.0,
            host_name="host-abc",
            plugin_type=plugin_base.HOST,
        )
        fresh_plugin2.kb_path = temp_dir
        fresh_plugin2.load_checkpoint(alt_path)
        assert fresh_plugin2.get_operating_mode() == plugin_base.DETECTING
        assert getattr(fresh_plugin2, "custom_state", None) == {"learned_count": 42}

    def test_checkpoint_missing_file_raises_filenotfound(self, tmp_path):
        """Validates that loading a nonexistent checkpoint raises FileNotFoundError."""
        plugin = plugin_base.SANT_Plugin(
            name="Missing Detector",
            fields=["x"],
            version=1.0,
            host_name="node1",
        )
        plugin.kb_path = str(tmp_path)
        with pytest.raises(exceptions.FileNotFoundError):
            plugin.load_checkpoint()

    def test_checkpoint_version_in_filename_and_no_fallback_on_version_mismatch(
        self, tmp_path, capsys
    ):
        """Verifies checkpoint filename contains version, no fallback occurs on mismatch, and warning prints."""
        temp_dir = str(tmp_path)

        # 1. Save checkpoint for version 1.0.
        v1_plugin = plugin_base.SANT_Plugin(
            name="Version Detector",
            fields=["f1"],
            version=1.0,
            host_name="node-1",
            plugin_type=plugin_base.HOST,
        )
        v1_plugin.kb_path = temp_dir
        v1_path = v1_plugin.save_checkpoint()

        # Verify the filename contains the version.
        assert v1_path.endswith("model_1.0.ckpt")
        assert os.path.exists(v1_path)

        # 2. Instantiate live plugin with version 2.0 pointing to same KB dir.
        v2_plugin = plugin_base.SANT_Plugin(
            name="Version Detector",
            fields=["f1"],
            version=2.0,
            host_name="node-1",
            plugin_type=plugin_base.HOST,
        )
        v2_plugin.kb_path = temp_dir

        # Verify has_checkpoint() returns False (no fallback to model_1.0.ckpt) and prints warning.
        has_ckpt = v2_plugin.has_checkpoint()
        output = capsys.readouterr().out
        assert has_ckpt is False
        assert "Warning" in output
        assert "will not be used as fallback" in output

        # Verify load_checkpoint() raises FileNotFoundError with no fallback and prints warning.
        with pytest.raises(exceptions.FileNotFoundError):
            v2_plugin.load_checkpoint()
        output2 = capsys.readouterr().out
        assert "Warning" in output2

        # Verify explicit path load with mismatch prints warning.
        v2_plugin.load_checkpoint(v1_path)
        output3 = capsys.readouterr().out
        assert "Warning" in output3
        assert "does not match live plugin version" in output3
