import json
import tempfile
import unittest
from pathlib import Path

from backend.app.inference import InferenceUnavailable, ModelInferenceService


class ExportGuardTests(unittest.TestCase):
    def test_experimental_export_cannot_serve_general_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("model.pt", "ood_stats.npz"):
                (root / name).write_bytes(b"unused")
            for name, value in {
                "class_map.json": [],
                "preprocess.json": {},
                "ood_calibration.json": {"version": 2, "calibrated": True},
                "evaluation.json": {"experimental": True},
            }.items():
                (root / name).write_text(json.dumps(value))
            with self.assertRaisesRegex(InferenceUnavailable, "experimental"):
                ModelInferenceService(root)


if __name__ == "__main__":
    unittest.main()
