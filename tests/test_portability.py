"""Check the differences between a Git checkout and an extracted submission."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.regression.artifact import csv_sha256, current_source_revision, file_sha256


class PortabilityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_archive_uses_stamp_even_inside_another_repository(self):
        (self.root / "REVISION").write_text("a" * 40 + "\n")
        with patch("subprocess.check_output") as git:
            self.assertEqual(current_source_revision(self.root), "a" * 40)
            git.assert_not_called()

    def test_checkout_prefers_head(self):
        (self.root / ".git").mkdir()
        with patch("subprocess.check_output", return_value="b" * 40 + "\n"):
            self.assertEqual(current_source_revision(self.root), "b" * 40)

    def test_unstamped_copy_does_not_invent_a_commit(self):
        (self.root / "REVISION").write_text("$Format:%H$")
        self.assertIn("unknown", current_source_revision(self.root))
        (self.root / ".git").mkdir()
        with patch("subprocess.check_output", side_effect=FileNotFoundError):
            self.assertIn("unknown", current_source_revision(self.root))

    def test_csv_hash_accepts_line_endings_but_detects_edits(self):
        path = self.root / "data.csv"
        path.write_bytes(b"id,value\n1,2\n")
        expected = csv_sha256(path)
        path.write_bytes(b"id,value\r\n1,2\r\n")
        self.assertEqual(csv_sha256(path), expected)
        self.assertNotEqual(file_sha256(path), expected)
        path.write_bytes(b"id,value\n1,3\n")
        self.assertNotEqual(csv_sha256(path), expected)
