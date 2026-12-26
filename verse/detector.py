"""CPU adapter for the shared serialization module's context manager.

The submitted path is run.py -> reader.verified.prepare. This small adapter
keeps verse.predict importable without any unrelated experiment modules.
"""

import json
from pathlib import Path


class Detector:
    def __init__(self, model):
        self.root = Path(model)
        self.info = json.loads((self.root / "seal.json").read_bytes())
        self.task = self.info["task"]
        self.engine = None

    def __enter__(self):
        from reader.verified import VerifiedReader, verified_weights

        first = self.root / "reader288"
        second = self.root / "reader384"
        fusion, _ = verified_weights(
            first, second, self.root / "fusion.json", self.root / "confirmation.json",
            self.info["policy"],
        )
        self.engine = VerifiedReader(self.root / "base", first, second, fusion, "cpu")
        return self

    def predict(self, text):
        if self.engine is None:
            raise RuntimeError("Open the detector in a context manager")
        return self.engine.predict(text)

    def __exit__(self, *exc):
        self.engine = None
