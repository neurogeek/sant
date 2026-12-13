"""Unit tests for the SANT OS Allowlist Detector Plugin (santlib.plugins.os_allowlist)."""

import os

import pytest

from santlib import exceptions
from santlib.plugins import os_allowlist, plugin_base


@pytest.fixture
def custom_allowlist_file(tmp_path) -> str:
    """Creates a temporary allowlist file for testing and returns its path."""
    allowlist_path = tmp_path / "custom_allowlist.txt"
    allowlist_path.write_text(
        "# Sample Allowlist\n"
        "Darwin|24.1.0|arm64\n"
        "Linux|6.6.0|x86_64\n"
        "Windows|10.0.22631|AMD64\n",
        encoding="utf-8",
    )
    return str(allowlist_path)


class TestOSAllowlistDetector:
    """Test suite covering the OS Allowlist Detector plugin."""

    def test_module_metadata(self):
        """Verifies plugin module metadata conforms to the SANT plugin contract."""
        assert os_allowlist.SANT_MODULE_NAME == "OS Allowlist Detector"
        assert os_allowlist.SANT_MODULE_VERSION == 1.0
        assert os_allowlist.SANT_CLIENT_FIELDS == ["os"]
        assert os_allowlist.SANT_MODULE_RESPONSES == plugin_base.SINGLE_RESPONSE
        assert os_allowlist.SANT_PLUGIN_TYPE == plugin_base.GLOBAL
        assert os_allowlist.ALERT_THRESHOLD == 1.0

    def test_default_kb_allowlist_loading(self):
        """Validates that detector defaults to loading from self.kb_path."""
        detector = os_allowlist.OSAllowlistDetector()

        # Path must match os.path.sep.join([self.kb_path, 'os_allowlist_detector', 'allowlist.txt']).
        expected_path = os.path.sep.join(
            [detector.kb_path, "os_allowlist_detector", "allowlist.txt"]
        )
        assert detector.allowlist_file_path == expected_path
        assert detector.get_operating_mode() == plugin_base.DETECTING

        # Check default loaded entries.
        assert detector.is_os_allowed("Darwin", "24.1.0", "arm64") is True
        assert detector.is_os_allowed("Linux", "6.6.0", "x86_64") is True
        assert detector.is_os_allowed("FreeBSD", "14.0", "amd64") is False

    def test_custom_file_path_loading(self, custom_allowlist_file):
        """Validates loading from an explicit file path override."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)
        expected = {
            "Darwin|24.1.0|arm64",
            "Linux|6.6.0|x86_64",
            "Windows|10.0.22631|AMD64",
        }
        assert detector.get_allowlist() == expected

    def test_missing_file_raises_filenotfound(self, tmp_path):
        """Validates FileNotFoundError when allowlist file does not exist."""
        nonexistent = os.path.join(str(tmp_path), "nonexistent.txt")
        with pytest.raises(exceptions.FileNotFoundError):
            os_allowlist.OSAllowlistDetector(allowlist_file_path=nonexistent)

    def test_add_and_remove_entries(self, custom_allowlist_file):
        """Validates adding and removing allowlist entries at runtime."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)

        # Add a new entry.
        detector.add_allowed_os(("FreeBSD", "14.0", "amd64"))
        assert detector.is_os_allowed("FreeBSD", "14.0", "amd64") is True

        # Remove the entry.
        detector.remove_allowed_os("FreeBSD|14.0|amd64")
        assert detector.is_os_allowed("FreeBSD", "14.0", "amd64") is False

        # Invalid formats raise InvalidArgumentError.
        with pytest.raises(exceptions.InvalidArgumentError):
            detector.add_allowed_os("invalid_format_string")

        with pytest.raises(exceptions.InvalidArgumentError):
            detector.add_allowed_os(("OnlyTwo", "Elements"))

        with pytest.raises(exceptions.InvalidArgumentError):
            detector.add_allowed_os({"name": "Linux"})

    def test_validate_os_data(self, custom_allowlist_file):
        """Tests validity checking on raw OS metadata dictionaries."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)

        # Valid OS metadata.
        valid_os = {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"}
        is_valid, name, ver, arch = detector.validate_os_data(valid_os)
        assert is_valid is True
        assert name == "Linux"
        assert ver == "6.6.0"
        assert arch == "x86_64"

        # Missing or None version.
        missing_ver = {"name": "Linux", "version": None, "architecture": "x86_64"}
        is_valid, name, ver, arch = detector.validate_os_data(missing_ver)
        assert is_valid is False
        assert ver == "None"

        # Empty string architecture.
        empty_arch = {"name": "Linux", "version": "6.6.0", "architecture": "  "}
        is_valid, name, ver, arch = detector.validate_os_data(empty_arch)
        assert is_valid is False

        # Non-dict data.
        is_valid, name, ver, arch = detector.validate_os_data("not_a_dict")
        assert is_valid is False
        assert (name, ver, arch) == ("None", "None", "None")

    def test_detecting_mode_authorized_os(self, custom_allowlist_file):
        """Validates that authorized OS data passes in DETECTING mode without alerts."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)

        batch = {
            "timestamp": "2026-11-29T12:00:00Z",
            "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"},
        }
        resp = detector.ingest_batch(batch)
        assert resp.status == plugin_base.DETECTING
        assert resp.alert is False
        assert resp.anomaly_score == 0.0
        assert resp.threshold == 1.0
        assert resp.culprit == ""

    def test_detecting_mode_unauthorized_os_alert(self, custom_allowlist_file):
        """Validates that unauthorized OS triggers alert with threshold 1 and piped culprit."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)

        # Telemetry with unauthorized OS (Solaris).
        batch = {
            "timestamp": "2026-11-29T12:00:00Z",
            "os": {"name": "SunOS", "version": "5.11", "architecture": "sparc"},
        }
        resp = detector.ingest_batch(batch)
        assert resp.status == plugin_base.DETECTING
        assert resp.alert is True
        assert resp.anomaly_score == 1.0
        assert resp.threshold == 1.0
        assert resp.culprit == "SunOS|5.11|sparc"

    def test_detecting_mode_invalid_os_alert(self, custom_allowlist_file):
        """Validates that malformed OS data in DETECTING mode triggers alert with piped culprit."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)

        # Missing version in telemetry.
        batch = {
            "timestamp": "2026-11-29T12:00:00Z",
            "os": {"name": "Linux", "architecture": "x86_64"},
        }
        resp = detector.ingest_batch(batch)
        assert resp.alert is True
        assert resp.anomaly_score == 1.0
        assert resp.threshold == 1.0
        assert resp.culprit == "Linux|None|x86_64"

        # Missing 'os' field completely.
        no_os_batch = {"timestamp": "2026-11-29T12:00:00Z", "cpu": 50.0}
        resp_no_os = detector.ingest_batch(no_os_batch)
        assert resp_no_os.alert is True
        assert resp_no_os.culprit == "None|None|None"

    def test_batch_as_list_of_events(self, custom_allowlist_file):
        """Validates processing a multi-event list batch."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)

        # 1. All events in batch have allowed OS.
        valid_batch = [
            {
                "timestamp": f"2026-11-29T12:00:{i:02d}Z",
                "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"},
            }
            for i in range(10)
        ]
        resp_valid = detector.ingest_batch(valid_batch)
        assert resp_valid.alert is False

        # 2. One event in batch has unauthorized OS.
        rogue_batch = [
            {
                "timestamp": "2026-11-29T12:00:00Z",
                "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"},
            },
            {
                "timestamp": "2026-11-29T12:00:01Z",
                "os": {"name": "AIX", "version": "7.3", "architecture": "ppc64"},
            },
        ]
        resp_rogue = detector.ingest_batch(rogue_batch)
        assert resp_rogue.alert is True
        assert resp_rogue.anomaly_score == 1.0
        assert resp_rogue.culprit == "AIX|7.3|ppc64"

    def test_invalid_batch_types(self, custom_allowlist_file):
        """Verifies InvalidArgumentError on unsupported batch structures."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)

        with pytest.raises(exceptions.InvalidArgumentError):
            detector.ingest_batch("string_is_not_a_batch")

        with pytest.raises(exceptions.InvalidArgumentError):
            detector.ingest_batch([])

    def test_global_scope_and_checkpoint_paths(self, custom_allowlist_file):
        """Validates that OSAllowlistDetector is always GLOBAL and uses 'global' scope."""
        detector = os_allowlist.OSAllowlistDetector(
            allowlist_file_path=custom_allowlist_file,
            # Provided host_name must be ignored for scope.
            host_name="worker-host-01",
        )
        assert detector.plugin_type == plugin_base.GLOBAL
        assert detector.get_scope_dir() == "global"
        expected_path = os.path.join(
            detector.kb_path, "os_allowlist_detector", "global", "model_1.0.ckpt"
        )
        assert detector.get_checkpoint_path() == expected_path

    def test_os_allowlist_checkpoint_save_and_load(self, tmp_path, custom_allowlist_file):
        """Validates serialization and deserialization of OSAllowlistDetector state."""
        temp_dir = str(tmp_path)
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)
        detector.kb_path = temp_dir

        # Save checkpoint.
        saved_path = detector.save_checkpoint()
        expected_path = os.path.join(temp_dir, "os_allowlist_detector", "global", "model_1.0.ckpt")
        assert saved_path == expected_path
        assert os.path.exists(saved_path)

        # Restore into new instance and verify allowlist is populated.
        fresh_detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=custom_allowlist_file)
        fresh_detector.kb_path = temp_dir
        fresh_detector.allowlist.clear()
        assert len(fresh_detector.allowlist) == 0

        fresh_detector.load_checkpoint()
        assert len(fresh_detector.allowlist) == 3
        assert fresh_detector.is_os_allowed("Darwin", "24.1.0", "arm64") is True
        assert fresh_detector.is_os_allowed("Linux", "6.6.0", "x86_64") is True
