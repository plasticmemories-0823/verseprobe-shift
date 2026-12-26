"""In-memory examples and empty stand-in files only. No evaluation records."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package_shift import confirm
from reader.windows import digest


class ReceiptChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "synthetic"
        self.meta = self.root / "diagnostics"
        self.run.mkdir()

        def put(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding="utf8")
            return digest(path)

        self.put = put
        first = self.root / "weights"
        ckpt = [put(first / k / "checkpoint.json", k) for k in ("reader288", "reader384")]
        cal = put(first / "fusion.json", "sample")
        stamp = {
            "checkpoint": put(self.meta / "fit/checkpoint.json", {"weights": "example"}),
            "weights": "example",
            "code": {"example.py": put(self.root / "example.py", "sample")},
            "frozen_fusion": cal,
        }
        pair = {"weights": [0.5, 0.5], "offset": [0.0, 0.0, 0.0]}
        fixed = {"pair": pair, "candidate": [0.4, 0.6, -0.1]}
        for tag, count in (("dev", 830), ("blind", 2806)):
            folder = self.meta / ("comparison-" + tag)
            lock = put(folder / "lock.json", {"stamp": stamp, "fixed": fixed})
            data = dict(stage=tag, groups=count, rows=3 * count, official_training_only=True,
                        gate={"passed": True}, stamp=stamp, fixed=fixed, frozen=lock,
                        paired_checkpoints=ckpt)
            sha = put(folder / "report.json", data)
            put(folder / "audit.json", dict(verified=True, stage=tag, summary_sha256=sha,
                                           admission_passed=True))
        self.method = {
            **pair, "variant": "conditional-human-refined", "checkpoints": ckpt,
            "adjustment": fixed["candidate"], "calibration": cal,
            "confirmation": put(first / "confirmation.json", "control"),
            "specialist_driver": put(self.root / "specialist_predict.py", "fixture"),
            "inference_code": put(self.root / "reader/verified.py", "pair"),
            "specialist": {
                **stamp, "calibration": digest(self.meta / "comparison-dev/lock.json"),
                "confirmation": digest(self.meta / "comparison-blind/report.json"),
                "serving_code": put(self.root / "specialist_serve.py", "test"),
            },
        }
        self.write()

    def write(self):
        self.put(self.run / "method.json", self.method)
        self.put(self.run / "receipt.json", {**self.method, "rows": 1000})

    def test_consistent_metadata(self):
        confirm(self.run, self.root)

    def test_wrong_variant(self):
        self.method.pop("variant")
        self.write()
        with self.assertRaises(ValueError):
            confirm(self.run, self.root)

    def test_wrong_adjustment_in_both_files(self):
        self.method["adjustment"][0] += 0.01
        self.write()
        with self.assertRaises(ValueError):
            confirm(self.run, self.root)

    def test_stale_report(self):
        report = self.meta / "comparison-blind/report.json"
        report.write_bytes(report.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            confirm(self.run, self.root)

    def test_mixed_run(self):
        self.put(self.run / "receipt.json", dict(self.method, adjustment=[]))
        with self.assertRaises(ValueError):
            confirm(self.run, self.root)

    def test_driver_changed(self):
        self.put(self.root / "specialist_predict.py", "other")
        with self.assertRaises(ValueError):
            confirm(self.run, self.root)


if __name__ == "__main__":
    unittest.main()
