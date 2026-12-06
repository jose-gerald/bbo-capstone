import unittest

import numpy as np

import week13_analysis as analysis


class Week13Tests(unittest.TestCase):
    def test_week13_appends_the_supplied_results_to_week12(self):
        counts = [22, 22, 27, 42, 32, 32, 42, 52]
        outputs = [
            5.784577939685461e-07,
            0.504250309065441,
            -0.008661206127759944,
            0.5806590671019909,
            4444.201237679306,
            -0.23238089484009838,
            2.5281490776707107,
            9.907382360427,
        ]
        for function_id in range(1, 9):
            with self.subTest(function=function_id):
                x, y = analysis.load_data(function_id)
                previous = analysis.ROOT / "week_12" / f"function_{function_id}"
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
        result = analysis.review(7, (0.104463, 0.16, 0.305084, 0.307742, 0.380288, 0.74))
        self.assertEqual(result["y"][-1], result["y"].max())
        self.assertTrue(np.isfinite(result["candidate_mean"]))
        self.assertTrue(np.isfinite(result["candidate_sd"]))
        self.assertTrue(np.isfinite(result["candidate_ei"]))


if __name__ == "__main__":
    unittest.main()
