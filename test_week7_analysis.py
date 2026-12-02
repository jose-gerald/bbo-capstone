import unittest

import numpy as np

import week7_analysis as analysis


class Week7Tests(unittest.TestCase):
    def test_week7_appends_the_supplied_results_to_week6(self):
        counts = [16, 16, 21, 36, 26, 26, 36, 46]
        outputs = [
            -1.8511875294355437e-19,
            0.5026839959631528,
            -0.02168773555850216,
            0.40416554672273763,
            4440.9988450241335,
            -0.32418985718078813,
            2.3612418044073404,
            9.882295880809,
        ]
        for function_id in range(1, 9):
            with self.subTest(function=function_id):
                x, y = analysis.load_data(function_id)
                previous = analysis.ROOT / "week_6" / f"function_{function_id}"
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
        result = analysis.review(8, (0.04, 0.172081, 0.192545, 0.098569, 0.479106, 0.680248, 0.218656, 0.8316))
        self.assertEqual(result["y"][-1], result["y"].max())
        self.assertTrue(np.isfinite(result["candidate_mean"]))
        self.assertTrue(np.isfinite(result["candidate_sd"]))
        self.assertTrue(np.isfinite(result["candidate_ei"]))


if __name__ == "__main__":
    unittest.main()
