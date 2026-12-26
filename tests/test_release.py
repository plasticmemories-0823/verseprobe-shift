"""Public metadata, training boundaries and the official JSON contract."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from reader.windows import digest
import reproduce
from study import split
from study.score_transfer import matching
from verse.predict import infer, validate


class ReleaseTests(unittest.TestCase):
    def test_source_and_fusion_are_bound_to_both_checkpoints(self):
        reproduce.verify_source()
        files = reproduce.WEIGHTS
        checkpoints = [digest(files / n / "checkpoint.json") for n in reproduce.READERS]
        receipt = reproduce.read(files / "fusion.json")
        model = matching(receipt, checkpoints)["learned"]
        self.assertAlmostEqual(model.weights[0], 0.7268768463407527)
        self.assertAlmostEqual(sum(model.weights), 1)
        self.assertAlmostEqual(sum(model.offset), 0)
        with self.assertRaises(ValueError):
            matching(receipt, checkpoints[::-1])

    def test_components_ignore_case_spacing_and_composition(self):
        self.assertEqual(split.canonical(" E\u0301  T "), split.canonical("é\nt"))
        with self.assertRaises(ValueError):
            split.source(2, {})

    def test_refuse_unknown_training_bytes_before_creating_a_split(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "unknown.json"
            source.write_bytes(b"[]")
            with self.assertRaises(ValueError):
                reproduce.prepare_training(source, root / "work")
            self.assertFalse((root / "work").exists())

    def test_install_checks_source_and_preserves_existing_assets(self):
        with tempfile.TemporaryDirectory() as td:
            left, right = Path(td) / "left", Path(td) / "right"
            left.write_bytes(b"a")
            with self.assertRaises(ValueError):
                reproduce.install(left, right, "0" * 64)
            self.assertFalse(right.exists())
            reproduce.install(left, right, digest(left))
            reproduce.install(left, right, digest(left))
            left.write_bytes(b"b")
            with self.assertRaises(ValueError):
                reproduce.install(left, right, digest(left))
            self.assertEqual(right.read_bytes(), b"a")

    def test_scoring_sees_text_only_and_preserves_id_types_and_order(self):
        with tempfile.TemporaryDirectory() as td:
            source, result = Path(td) / "in", Path(td) / "out"
            keys = [8, "8", 13, "13"]
            rows = [dict(id=k, text=str(i % 2)) for i, k in enumerate(keys)]
            source.write_text(json.dumps(rows), encoding="utf8")
            seen = []

            def score(text):
                seen.append(text)
                return int(text)

            writer = io.StringIO()
            proof = infer(source, writer, score, 1)
            result.write_text(writer.getvalue(), encoding="utf8")
            validate(result, 1, proof)
            self.assertEqual(seen, [r["text"] for r in rows])
            prediction = reproduce.read(result)
            self.assertEqual([r["id"] for r in prediction], keys)
            self.assertTrue(all(set(r) == {"id", "label"} for r in prediction))
            result.write_text(json.dumps(prediction[::-1]), encoding="utf8")
            with self.assertRaises(ValueError):
                validate(result, 1, proof)
            with self.assertRaises(ValueError):
                infer(source, io.StringIO(), lambda _: True, 1)
            rows[0]["extra"] = 1
            source.write_text(json.dumps(rows), encoding="utf8")
            with self.assertRaises(ValueError):
                infer(source, io.StringIO(), score, 1)

    def test_training_plan_keeps_confirmation_out_of_calibration(self):
        calls = []
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            with (
                patch.object(reproduce, "launch", side_effect=lambda *a: calls.append(a)),
                patch("reader.verified.verified_weights", return_value=(None, {"weights": []})),
                patch("builtins.print"),
            ):
                reproduce.train(work, "cuda")
            self.assertEqual(len(calls), 8)
            for call, name in zip(calls[:2], reproduce.READERS, strict=True):
                self.assertEqual(call[:4], ("fit_author", work / "token-1", reproduce.BASE, work / name))
                actual = dict(zip(call[4::2], call[5::2], strict=True))
                spec = reproduce.read(reproduce.WEIGHTS / name / "checkpoint.json")["settings"]
                settings = (
                    "epochs", "length", "groups", "accum", "freeze", "lr",
                    "relative", "smoothing", "seed", "limit", "device",
                )
                self.assertEqual(actual, {"--" + key: spec[key] for key in settings})
            self.assertEqual(calls[-1][-2:], ("--fixed", work / "dev-fusion" / "fusion.json"))
            self.assertNotIn("--fixed", calls[4])

    def test_reported_confirmation_matches_the_confusion_matrix(self):
        original = reproduce.read(reproduce.WEIGHTS / "confirmation.json")["as_deployed"]
        candidate = original["learned"]
        matrix = np.array(candidate["metrics"]["confusion"])
        self.assertEqual(matrix.sum(), 8418)
        scores = 2 * np.diag(matrix) / (matrix.sum(0) + matrix.sum(1))
        self.assertAlmostEqual(scores.mean(), candidate["metrics"]["macro_f1"])
        baseline = np.array(original["first_raw"]["confusion"])
        change = candidate["vs_first"]
        self.assertEqual(matrix.trace() - baseline.trace(), change["gained"] - change["lost"])
