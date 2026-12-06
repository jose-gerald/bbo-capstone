import unittest

import numpy as np

import week8_analysis as analysis


class Week8Tests(unittest.TestCase):
    def test_week8_appends_the_supplied_results_to_week7(self):
        counts = [17, 17, 22, 37, 27, 27, 37, 47]
        outputs = [
            6.96445539771137e-12,
            0.5889186328986636,
            -0.025901604991450396,
            0.28280832871032446,
            4305.328308313974,
            -0.3382103133903846,
            2.3886836017768034,
            9.887895880809,
        ]
        for function_id in range(1, 9):
            with self.subTest(function=function_id):
                x, y = analysis.load_data(function_id)
                previous = analysis.ROOT / "week_7" / f"function_{function_id}"
                self.assertEqual(len(y), counts[function_id - 1])
                np.testing.assert_array_equal(x[:-1], np.load(previous / "inputs.npy"))
                np.testing.assert_array_equal(y[:-1], np.load(previous / "outputs.npy").reshape(-1))
                self.assertAlmostEqual(y[-1], outputs[function_id - 1], places=12)

    def test_duplicate_and_out_of_domain_candidates_are_rejected(self):
        x, _ = analysis.load_data(3)
        with self.assertRaisesRegex(ValueError, "already been observed"):
            analysis.review(3, x[-1])
        with self.assertRaisesRegex(ValueError, "outside"):
            analysis.review(3, (0.5, 0.5, 1.1))

    def test_candidate_has_finite_diagnostics(self):
        result = analysis.review(8, (0.07, 0.172081, 0.192545, 0.098569, 0.479106, 0.680248, 0.218656, 0.8316))
        self.assertEqual(result["y"][-1], result["y"].max())
        self.assertTrue(np.isfinite(result["candidate_mean"]))
        self.assertTrue(np.isfinite(result["candidate_sd"]))
        self.assertTrue(np.isfinite(result["candidate_ei"]))


if __name__ == "__main__":
    unittest.main()
