"""Exercise local packaging with generated IDs. No model or task data required."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from build_submission import build
from reader.windows import digest
from reproduce import PHASE2
from verse.predict import add_id


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.out = self.root / "archive.zip"
        self.report = self.root / "report"
        self.report.write_bytes(b"%PDF-1.7\n%%EOF\n")
        self.repo = "https://github.com/example/unit-test"
        self.create_fixture(range(1000))

    def create_fixture(self, keys):
        proof = hashlib.sha256()
        rows = []
        for key in keys:
            add_id(proof, key)
            rows.append(dict(id=key, label=key % 3))
        prediction = self.run / "prediction.json"
        prediction.write_text(json.dumps(rows), encoding="utf8")
        receipt = dict(
            task=1, policy="learned", phase=2, rows=len(rows), input=PHASE2,
            prediction=digest(prediction), ordered_id_digest=proof.hexdigest(),
        )
        (self.run / "receipt.json").write_text(json.dumps(receipt), encoding="utf8")

    def test_exact_files_contents_and_no_overwrite(self):
        result = build(self.run, self.report, self.repo, self.out)
        self.assertEqual(digest(self.out), result)
        with ZipFile(self.out) as archive:
            self.assertEqual(
                archive.namelist(),
                ["prediction.json", "technical_report.pdf", "github_url.txt"],
            )
            self.assertEqual(archive.read("technical_report.pdf"), self.report.read_bytes())
            self.assertEqual(archive.read("github_url.txt").decode(), self.repo + "\n")
            self.assertEqual(
                archive.read("prediction.json"), (self.run / "prediction.json").read_bytes()
            )
        with self.assertRaises(FileExistsError):
            build(self.run, self.report, self.repo, self.out)

    def test_reject_nonunique_ids_even_with_consistent_receipt(self):
        self.create_fixture([0, *range(999)])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            build(self.run, self.report, self.repo, self.out)
        self.assertFalse(self.out.exists())

    def test_reject_incomplete_and_changed_predictions(self):
        self.create_fixture(range(999))
        with self.assertRaises(ValueError):
            build(self.run, self.report, self.repo, self.out)
        self.create_fixture(range(1000))
        (self.run / "prediction.json").write_bytes(b"[]")
        with self.assertRaises(ValueError):
            build(self.run, self.report, self.repo, self.out)
        self.assertFalse(self.out.exists())

    def test_reject_broken_report_and_multiline_url(self):
        with self.assertRaises(ValueError):
            build(self.run, self.report, "https://github.com/OWNER/REPOSITORY", self.out)
        with self.assertRaises(ValueError):
            build(self.run, self.report, self.repo + "\nextra", self.out)
        self.report.write_bytes(b"%PDF-1.7\n")
        with self.assertRaises(ValueError):
            build(self.run, self.report, self.repo, self.out)
        self.assertFalse(self.out.exists())
