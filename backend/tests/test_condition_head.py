"""The optional condition head may relabel an accepted photo only above its fitted cutoff."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from backend.app.condition_head import ConditionHead


class ConditionHeadTests(unittest.TestCase):
    def test_pairing_and_optional_override(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for name in ("model.pt", "healthy_paddy.pt"):
                (directory / name).write_bytes(name.encode())
            weights = torch.zeros(2, 3072)
            weights[1, 0] = 6
            labels = ["Corn_Healthy", "Rice_Healthy"]
            state = {"version": 1, "labels": labels, "weights": weights, "bias": torch.zeros(2), "threshold": .9,
                     "base_sha256": hashlib.sha256(b"model.pt").hexdigest(),
                     "rice_sha256": hashlib.sha256(b"healthy_paddy.pt").hexdigest()}
            torch.save(state, directory / "condition_head.pt")
            head = ConditionHead(directory, labels, "cpu")
            v = torch.zeros(1, 1536)
            self.assertEqual(head.choose(v, v, 0, .72), (0, .72))
            v[0, 0] = 1
            index, score = head.choose(v, v, 0, .72)
            self.assertEqual(index, 1)
            self.assertGreater(score, .99)
            with self.assertRaises(ValueError):
                ConditionHead(directory, list(reversed(labels)), "cpu")
            (directory / "model.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                ConditionHead(directory, labels, "cpu")
