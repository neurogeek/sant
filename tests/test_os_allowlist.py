"""Unit tests for the SANT OS Allowlist Detector Plugin (santlib.plugins.os_allowlist)."""

import os
import tempfile
import unittest

from santlib import exceptions
from santlib.plugins import plugin_base
from santlib.plugins import os_allowlist


class TestOSAllowlistDetector(unittest.TestCase):
    """Test suite covering the OS Allowlist Detector plugin."""

    def setUp(self):
        """Creates a temporary allowlist file for testing."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.custom_file = os.path.join(self.temp_dir.name, "custom_allowlist.txt")
        with open(self.custom_file, "w", encoding="utf-8") as f:
            f.write("# Sample Allowlist\n")
            f.write("Darwin|24.1.0|arm64\n")
            f.write("Linux|6.6.0|x86_64\n")
            f.write("Windows|10.0.22631|AMD64\n")

    def tearDown(self):
        """Cleans up temporary directory and files."""
        self.temp_dir.cleanup()

    def test_module_metadata(self):
        """Verifies plugin module metadata conforms to the SANT plugin contract."""
        self.assertEqual(os_allowlist.SANT_MODULE_NAME, "OS Allowlist Detector")
        self.assertEqual(os_allowlist.SANT_MODULE_VERSION, 1.0)
        self.assertEqual(os_allowlist.SANT_CLIENT_FIELDS, ["os"])
        self.assertEqual(os_allowlist.SANT_MODULE_RESPONSES, plugin_base.SINGLE_RESPONSE)
        self.assertEqual(os_allowlist.SANT_PLUGIN_TYPE, plugin_base.GLOBAL)
        self.assertEqual(os_allowlist.ALERT_THRESHOLD, 1.0)

    def test_default_kb_allowlist_loading(self):
        """Validates that detector defaults to loading from self.kb_path."""
        detector = os_allowlist.OSAllowlistDetector()

        # Path must match os.path.sep.join([self.kb_path, 'os_allowlist_detector', 'allowlist.txt']).
        expected_path = os.path.sep.join(
            [detector.kb_path, "os_allowlist_detector", "allowlist.txt"]
        )
        self.assertEqual(detector.allowlist_file_path, expected_path)
        self.assertEqual(detector.get_operating_mode(), plugin_base.DETECTING)

        # Check default loaded entries.
        self.assertTrue(detector.is_os_allowed("Darwin", "24.1.0", "arm64"))
        self.assertTrue(detector.is_os_allowed("Linux", "6.6.0", "x86_64"))
        self.assertFalse(detector.is_os_allowed("FreeBSD", "14.0", "amd64"))

    def test_custom_file_path_loading(self):
        """Validates loading from an explicit file path override."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)
        expected = {
            "Darwin|24.1.0|arm64",
            "Linux|6.6.0|x86_64",
            "Windows|10.0.22631|AMD64",
        }
        self.assertEqual(detector.get_allowlist(), expected)

    def test_missing_file_raises_filenotfound(self):
        """Validates FileNotFoundError when allowlist file does not exist."""
        nonexistent = os.path.join(self.temp_dir.name, "nonexistent.txt")
        with self.assertRaises(exceptions.FileNotFoundError):
            os_allowlist.OSAllowlistDetector(allowlist_file_path=nonexistent)

    def test_add_and_remove_entries(self):
        """Validates adding and removing allowlist entries at runtime."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)

        # Add a new entry.
        detector.add_allowed_os(("FreeBSD", "14.0", "amd64"))
        self.assertTrue(detector.is_os_allowed("FreeBSD", "14.0", "amd64"))

        # Remove the entry.
        detector.remove_allowed_os("FreeBSD|14.0|amd64")
        self.assertFalse(detector.is_os_allowed("FreeBSD", "14.0", "amd64"))

        # Invalid formats raise InvalidArgumentError.
        with self.assertRaises(exceptions.InvalidArgumentError):
            detector.add_allowed_os("invalid_format_string")

        with self.assertRaises(exceptions.InvalidArgumentError):
            detector.add_allowed_os(("OnlyTwo", "Elements"))

        with self.assertRaises(exceptions.InvalidArgumentError):
            detector.add_allowed_os({"name": "Linux"})

    def test_validate_os_data(self):
        """Tests validity checking on raw OS metadata dictionaries."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)

        # Valid OS metadata.
        valid_os = {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"}
        is_valid, name, ver, arch = detector.validate_os_data(valid_os)
        self.assertTrue(is_valid)
        self.assertEqual(name, "Linux")
        self.assertEqual(ver, "6.6.0")
        self.assertEqual(arch, "x86_64")

        # Missing or None version.
        missing_ver = {"name": "Linux", "version": None, "architecture": "x86_64"}
        is_valid, name, ver, arch = detector.validate_os_data(missing_ver)
        self.assertFalse(is_valid)
        self.assertEqual(ver, "None")

        # Empty string architecture.
        empty_arch = {"name": "Linux", "version": "6.6.0", "architecture": "  "}
        is_valid, name, ver, arch = detector.validate_os_data(empty_arch)
        self.assertFalse(is_valid)

        # Non-dict data.
        is_valid, name, ver, arch = detector.validate_os_data("not_a_dict")
        self.assertFalse(is_valid)
        self.assertEqual((name, ver, arch), ("None", "None", "None"))

    def test_detecting_mode_authorized_os(self):
        """Validates that authorized OS data passes in DETECTING mode without alerts."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)

        batch = {
            "timestamp": "2026-11-29T12:00:00Z",
            "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"},
        }
        resp = detector.ingest_batch(batch)
        self.assertEqual(resp.status, plugin_base.DETECTING)
        self.assertFalse(resp.alert)
        self.assertEqual(resp.anomaly_score, 0.0)
        self.assertEqual(resp.threshold, 1.0)
        self.assertEqual(resp.culprit, "")

    def test_detecting_mode_unauthorized_os_alert(self):
        """Validates that unauthorized OS triggers alert with threshold 1 and piped culprit."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)

        # Telemetry with unauthorized OS (Solaris).
        batch = {
            "timestamp": "2026-11-29T12:00:00Z",
            "os": {"name": "SunOS", "version": "5.11", "architecture": "sparc"},
        }
        resp = detector.ingest_batch(batch)
        self.assertEqual(resp.status, plugin_base.DETECTING)
        self.assertTrue(resp.alert)
        self.assertEqual(resp.anomaly_score, 1.0)
        self.assertEqual(resp.threshold, 1.0)
        self.assertEqual(resp.culprit, "SunOS|5.11|sparc")

    def test_detecting_mode_invalid_os_alert(self):
        """Validates that malformed OS data in DETECTING mode triggers alert with piped culprit."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)

        # Missing version in telemetry.
        batch = {
            "timestamp": "2026-11-29T12:00:00Z",
            "os": {"name": "Linux", "architecture": "x86_64"},
        }
        resp = detector.ingest_batch(batch)
        self.assertTrue(resp.alert)
        self.assertEqual(resp.anomaly_score, 1.0)
        self.assertEqual(resp.threshold, 1.0)
        self.assertEqual(resp.culprit, "Linux|None|x86_64")

        # Missing 'os' field completely.
        no_os_batch = {"timestamp": "2026-11-29T12:00:00Z", "cpu": 50.0}
        resp_no_os = detector.ingest_batch(no_os_batch)
        self.assertTrue(resp_no_os.alert)
        self.assertEqual(resp_no_os.culprit, "None|None|None")

    def test_batch_as_list_of_events(self):
        """Validates processing a multi-event list batch."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)

        # 1. All events in batch have allowed OS
        valid_batch = [
            {"timestamp": f"2026-11-29T12:00:{i:02d}Z", "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"}}
            for i in range(10)
        ]
        resp_valid = detector.ingest_batch(valid_batch)
        self.assertFalse(resp_valid.alert)

        # 2. One event in batch has unauthorized OS.
        rogue_batch = [
            {"timestamp": "2026-11-29T12:00:00Z", "os": {"name": "Linux", "version": "6.6.0", "architecture": "x86_64"}},
            {"timestamp": "2026-11-29T12:00:01Z", "os": {"name": "AIX", "version": "7.3", "architecture": "ppc64"}},
        ]
        resp_rogue = detector.ingest_batch(rogue_batch)
        self.assertTrue(resp_rogue.alert)
        self.assertEqual(resp_rogue.anomaly_score, 1.0)
        self.assertEqual(resp_rogue.culprit, "AIX|7.3|ppc64")

    def test_invalid_batch_types(self):
        """Verifies InvalidArgumentError on unsupported batch structures."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)

        with self.assertRaises(exceptions.InvalidArgumentError):
            detector.ingest_batch("string_is_not_a_batch")

        with self.assertRaises(exceptions.InvalidArgumentError):
            detector.ingest_batch([])

    def test_global_scope_and_checkpoint_paths(self):
        """Validates that OSAllowlistDetector is always GLOBAL and uses 'global' scope."""
        detector = os_allowlist.OSAllowlistDetector(
            allowlist_file_path=self.custom_file,
            host_name="worker-host-01",  # Provided host_name must be ignored for scope
        )
        self.assertEqual(detector.plugin_type, plugin_base.GLOBAL)
        self.assertEqual(detector.get_scope_dir(), "global")
        expected_path = os.path.join(
            detector.kb_path, "os_allowlist_detector", "global", "model_1.0.ckpt"
        )
        self.assertEqual(detector.get_checkpoint_path(), expected_path)

    def test_os_allowlist_checkpoint_save_and_load(self):
        """Validates serialization and deserialization of OSAllowlistDetector state."""
        detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)
        detector.kb_path = self.temp_dir.name

        # Save checkpoint
        saved_path = detector.save_checkpoint()
        expected_path = os.path.join(self.temp_dir.name, "os_allowlist_detector", "global", "model_1.0.ckpt")
        self.assertEqual(saved_path, expected_path)
        self.assertTrue(os.path.exists(saved_path))

        # Restore into new instance and verify allowlist is populated
        fresh_detector = os_allowlist.OSAllowlistDetector(allowlist_file_path=self.custom_file)
        fresh_detector.kb_path = self.temp_dir.name
        fresh_detector.allowlist.clear()
        self.assertEqual(len(fresh_detector.allowlist), 0)

        fresh_detector.load_checkpoint()
        self.assertEqual(len(fresh_detector.allowlist), 3)
        self.assertTrue(fresh_detector.is_os_allowed("Darwin", "24.1.0", "arm64"))
        self.assertTrue(fresh_detector.is_os_allowed("Linux", "6.6.0", "x86_64"))


if __name__ == "__main__":
    unittest.main()
