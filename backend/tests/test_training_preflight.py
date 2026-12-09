import tempfile
import unittest
import random
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from train import Sample, canonical_pair, deduplicate, split_known, plantdoc_sets


class PreflightTests(unittest.TestCase):
    def test_known_plantdoc_aliases(self):
        self.assertEqual(canonical_pair("Corn rust leaf"), canonical_pair("Corn_Common_Rust"))
        self.assertEqual(canonical_pair("Corn leaf blight"), canonical_pair("Corn_Blight"))
        self.assertEqual(canonical_pair("Wheat_Healthy"), ("wheat", "healthy"))

    def test_known_plantdoc_samples_use_primary_label(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "plantdoc_safe" / "train"
            for label in ("Corn leaf blight", "Apple leaf", "Tomato leaf"):
                directory = root / label
                directory.mkdir(parents=True)
                (directory / "sample.jpg").write_bytes(b"sample")
            (root.parent / "test").mkdir()
            with patch("train.DATA", Path(folder)):
                _, _, known, _ = plantdoc_sets(["Corn_Blight"], [], False)
            self.assertEqual(len(known), 1)
            self.assertEqual(known[0].label, "Corn_Blight")

    def test_duplicates_do_not_cross_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            samples = []
            for label_index, label in enumerate(("Corn_Blight", "Wheat_Healthy")):
                for index in range(5):
                    path = Path(folder) / f"{label}_{index}.png"
                    pixels = random.Random(label_index * 100 + index).randbytes(32 * 32 * 3)
                    image = Image.frombytes("RGB", (32, 32), pixels)
                    image.save(path)
                    samples.append(Sample(path, label, "primary"))
            duplicate = Path(folder) / "exact_duplicate.png"
            duplicate.write_bytes(samples[0].path.read_bytes())
            samples.append(Sample(duplicate, samples[0].label, "primary"))
            clean, _ = deduplicate(samples)
            self.assertEqual(len(clean), 10)
            splits, labels, _ = split_known(clean, False)
            self.assertEqual(len(labels), 2)
            paths = [{sample.path for sample in group} for group in splits.values()]
            self.assertTrue(paths[0].isdisjoint(paths[1]))
            self.assertTrue(paths[0].isdisjoint(paths[2]))
            self.assertTrue(paths[1].isdisjoint(paths[2]))

    def test_conflicting_labels_quarantine_both_images(self):
        with tempfile.TemporaryDirectory() as folder:
            one = Path(folder) / "one.png"
            two = Path(folder) / "two.png"
            Image.new("RGB", (16, 16), "green").save(one)
            two.write_bytes(one.read_bytes())
            clean, report = deduplicate([Sample(one, "Corn_Blight", "primary"),
                                         Sample(two, "Corn_Healthy", "primary")])
            self.assertEqual(clean, [])
            self.assertEqual(len(report["conflicts"]), 1)


if __name__ == "__main__":
    unittest.main()
