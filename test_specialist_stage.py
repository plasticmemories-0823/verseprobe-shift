"""Run with temporary files and an invented checkpoint."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reader.windows import digest
from stage_specialist import FILES, stage


class StageSpecialist(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "diagnostics"
        self.weights = self.root / "source.bin"
        self.weights.write_bytes(b"stand-in")
        self.dest = self.root / "private" / "check"
        for rel in FILES:
            path = self.data / rel
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(json.dumps({"weights": digest(self.weights)}), encoding="utf8")
        bound = patch("stage_specialist.ROOT", self.root)
        bound.start()
        self.addCleanup(bound.stop)

    def test_exact_and_no_overwrite(self):
        stage(self.weights, self.dest, self.data)
        self.assertEqual(self.weights.read_bytes(), (self.dest / "fit/reader.safetensors").read_bytes())
        for rel in FILES:
            self.assertEqual((self.data / rel).read_bytes(), (self.dest / rel).read_bytes())
        with self.assertRaises(ValueError):
            stage(self.weights, self.dest, self.data)

    def test_wrong_checkpoint(self):
        self.weights.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            stage(self.weights, self.dest, self.data)
        self.assertFalse(self.dest.exists())

    def test_public_output_rejected(self):
        with self.assertRaises(ValueError):
            stage(self.weights, self.root / "public", self.data)

    def test_two_different_locks(self):
        (self.data / "comparison-dev/lock.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            stage(self.weights, self.dest, self.data)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
