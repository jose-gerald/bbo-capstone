import unittest

import numpy as np

import week10_analysis as analysis


class Week10Tests(unittest.TestCase):
    def test_week10_appends_the_supplied_results_to_week9(self):
        counts = [19, 19, 24, 39, 29, 29, 39, 49]
        outputs = [
            -8.441865911319794e-16,
            0.4903516899211492,
            -0.012398821146971821,
            0.500322636465445,
            4441.30383906417,
            -0.26311919998503147,
            2.424262506699834,
            9.895095880809,
        ]
        for function_id in range(1, 9):
            with self.subTest(function=function_id):
                x, y = analysis.load_data(function_id)
                previous = analysis.ROOT / "week_9" / f"function_{function_id}"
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
        result = analysis.review(8, (0.12, 0.172081, 0.192545, 0.098569, 0.479106, 0.680248, 0.218656, 0.8316))
        self.assertEqual(result["y"][-1], result["y"].max())
        self.assertTrue(np.isfinite(result["candidate_mean"]))
        self.assertTrue(np.isfinite(result["candidate_sd"]))
        self.assertTrue(np.isfinite(result["candidate_ei"]))


if __name__ == "__main__":
    unittest.main()
