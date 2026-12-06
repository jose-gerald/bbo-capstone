import unittest
from unittest.mock import patch

import numpy as np

import week5_rigorous
import week6_analysis as analysis


class Week6Tests(unittest.TestCase):
    def test_week6_preserves_history_and_adds_reported_results(self):
        inputs = [
            [0.728781, 0.533209],
            [0.685945, 0.707439],
            [0.531105, 0.381367, 0.432945],
            [0.410203, 0.501435, 0.408440, 0.414399],
            [0.0, 1.0, 0.904788, 1.0],
            [0.339845, 0.299588, 0.673390, 0.799795, 0.0],
            [0.104463, 0.282231, 0.305084, 0.307742, 0.380288, 0.782028],
            [0.0, 0.172081, 0.192545, 0.098569, 0.479106, 0.680248, 0.218656, 0.8316],
        ]
        outputs = [
            5.1037496263398554e-14, 0.5603325008628115, -0.021064120611279068,
            -1.1156718399992331, 3368.029667270174, -0.23734394118748334,
            2.283413906419519, 9.875095880809,
        ]
        counts = [15, 15, 20, 35, 25, 25, 35, 45]
        for i in range(1, 9):
            with self.subTest(function=i):
                x, y = analysis.load_data(i)
                previous = analysis.ROOT / "week_5" / f"function_{i}"
                self.assertEqual(len(y), counts[i - 1])
                np.testing.assert_array_equal(x[:-1], np.load(previous / "inputs.npy"))
                np.testing.assert_array_equal(y[:-1], np.load(previous / "outputs.npy").reshape(-1))
                np.testing.assert_array_equal(x[-1], inputs[i - 1])
                self.assertEqual(y[-1], outputs[i - 1])

    def test_invalid_or_duplicate_candidate_is_rejected(self):
        x, _ = analysis.load_data(2)
        with self.assertRaisesRegex(ValueError, "already been observed"):
            analysis.review(2, x[-1])
        with self.assertRaisesRegex(ValueError, "outside"):
            analysis.review(2, (0.5, 1.1))
        with self.assertRaisesRegex(ValueError, "Invalid candidate"):
            analysis.review(2, (0.5,))

    def test_review_uses_latest_incumbent_and_reports_valid_candidate(self):
        with patch.object(week5_rigorous, "HYPERPARAMETER_TRIALS", 8), \
             patch.object(week5_rigorous, "REPLAY_CANDIDATES", 32), \
             patch.object(analysis, "FINAL_CANDIDATES", 200):
            result = analysis.review(6, (0.32, 0.299588, 0.673390, 0.799795, 0.0))
        self.assertEqual(result["y"][-1], max(result["y"]))
        self.assertTrue(np.isfinite(result["candidate_mean"]))
        self.assertTrue(np.isfinite(result["candidate_ei"]))
        self.assertTrue(np.all((result["local_candidate"] >= 0) & (result["local_candidate"] <= 1)))


if __name__ == "__main__":
    unittest.main()
