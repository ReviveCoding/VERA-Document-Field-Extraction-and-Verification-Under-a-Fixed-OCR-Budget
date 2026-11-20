"""Check that the archive audit detects lost inventory entries and changed data."""
import tempfile
import unittest
from pathlib import Path

from tools.audit import PROVENANCE, verify_measurements


class MeasurementInventoryTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.manifest = self.root / "measurements.sha256"
        self.original = (PROVENANCE / "measurements.sha256").read_text(encoding="utf-8")

    def test_empty_manifest(self):
        self.manifest.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inventory checksum mismatch"):
            verify_measurements(self.root, self.manifest)

    def test_missing_entry_and_file(self):
        self.manifest.write_text(self.original.partition("\n")[2], encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inventory checksum mismatch"):
            verify_measurements(self.root, self.manifest)

    def test_duplicate_replacing_entry_with_same_total_count(self):
        lines = self.original.splitlines(keepends=True)
        lines[-1] = lines[0]
        self.manifest.write_text("".join(lines), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inventory checksum mismatch"):
            verify_measurements(self.root, self.manifest)

    def test_modified_measurement_with_intact_manifest(self):
        self.manifest.write_text(self.original, encoding="utf-8")
        _, relative = self.original.splitlines()[0].split("  ", 1)
        path = self.root / relative
        path.parent.mkdir(parents=True)
        path.write_bytes(b"changed measurement\n")
        with self.assertRaisesRegex(ValueError, "Measurement checksum mismatch") as error:
            verify_measurements(self.root, self.manifest)
        self.assertIn(relative, str(error.exception))
