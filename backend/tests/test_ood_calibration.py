import unittest

import numpy as np

from train import calibrate_scores, ood_matrix


class CalibrationTests(unittest.TestCase):
    def test_extreme_known_outlier_cannot_reverse_distance_score(self):
        rng = np.random.default_rng(42)
        id_energy = rng.normal(-8, 2, 200)
        id_distance = np.maximum(1, rng.normal(50, 12, 200))
        id_energy[0], id_distance[0] = 8000, 100_000_000
        ood_energy = rng.normal(-2, 2, 200)
        ood_distance = np.maximum(1, rng.normal(90, 20, 200))

        calibration = calibrate_scores(id_energy, id_distance, ood_energy, ood_distance, False)
        self.assertGreaterEqual(calibration["energy_weight"], 0)
        self.assertGreaterEqual(calibration["distance_weight"], 0)
        self.assertEqual(calibration["version"], 2)

        weights = [calibration["energy_weight"], calibration["distance_weight"]]
        known_risk = calibration["intercept"] + ood_matrix(id_energy, id_distance, calibration) @ weights
        ood_risk = calibration["intercept"] + ood_matrix(ood_energy, ood_distance, calibration) @ weights
        self.assertGreaterEqual(np.mean(known_risk <= calibration["threshold"]), .94)
        self.assertGreater(np.mean(ood_risk > calibration["threshold"]), .5)


if __name__ == "__main__":
    unittest.main()
