import unittest

import numpy as np

import week12_analysis as analysis


class Week12Tests(unittest.TestCase):
    def test_week12_appends_the_supplied_results_to_week11(self):
        counts = [21, 21, 26, 41, 31, 31, 41, 51]
        outputs = [
            1.903528747738939e-07,
            0.6518047574703243,
            -0.00764549262667079,
            0.5540490281080115,
            4443.1486865216,
            -0.21093208867301544,
            2.2342284661597436,
            9.88964102857,
        ]
        for function_id in range(1, 9):
            with self.subTest(function=function_id):
                x, y = analysis.load_data(function_id)
                previous = analysis.ROOT / "week_11" / f"function_{function_id}"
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
        result = analysis.review(3, (0.38, 0.381367, 0.432945))
        self.assertEqual(result["y"][-1], result["y"].max())
        self.assertTrue(np.isfinite(result["candidate_mean"]))
        self.assertTrue(np.isfinite(result["candidate_sd"]))
        self.assertTrue(np.isfinite(result["candidate_ei"]))


if __name__ == "__main__":
    unittest.main()
