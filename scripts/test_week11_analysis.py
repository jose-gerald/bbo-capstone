import unittest

import numpy as np

import week11_analysis as analysis


class Week11Tests(unittest.TestCase):
    def test_week11_appends_the_supplied_results_to_week10(self):
        counts = [20, 20, 25, 40, 30, 30, 40, 50]
        outputs = [
            2.516204892459564e-09,
            0.596066408025189,
            -0.009640095852937028,
            0.4137313498833426,
            4442.342497174273,
            -0.40472011529073143,
            2.4321072274343045,
            9.887585222313,
        ]
        for function_id in range(1, 9):
            with self.subTest(function=function_id):
                x, y = analysis.load_data(function_id)
                previous = analysis.ROOT / "week_10" / f"function_{function_id}"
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
        result = analysis.review(7, (0.104463, 0.16, 0.305084, 0.307742, 0.380288, 0.82))
        self.assertEqual(result["y"][-1], result["y"].max())
        self.assertTrue(np.isfinite(result["candidate_mean"]))
        self.assertTrue(np.isfinite(result["candidate_sd"]))
        self.assertTrue(np.isfinite(result["candidate_ei"]))


if __name__ == "__main__":
    unittest.main()
