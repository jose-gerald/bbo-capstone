import unittest
from unittest.mock import patch

import numpy as np

import week5_rigorous as analysis


class AcquisitionTests(unittest.TestCase):
    def test_gaussian_expected_improvement_and_zero_uncertainty(self):
        mean = np.array([0.0, 2.0, -1.0])
        sd = np.array([1.0, 0.0, 0.0])
        scores = analysis.acquisition(mean, sd, 0.0)
        np.testing.assert_allclose(scores["EI"], [1 / np.sqrt(2 * np.pi), 2.0, 0.0])
        np.testing.assert_allclose(scores["UCB"], [2.0, 2.0, -1.0])

    def test_log_normal_expected_improvement_matches_simulation(self):
        mean = np.array([0.3])
        sd = np.array([0.7])
        model = {"log_output": True}
        with patch.object(analysis, "predict_gp", return_value=(mean, sd)):
            predicted_mean, predicted_sd, scores = analysis.posterior(model, np.zeros((1, 1)), 1.5)
        rng = np.random.default_rng(42)
        draws = np.exp(rng.normal(mean[0], sd[0], 500_000))
        self.assertAlmostEqual(predicted_mean[0], np.mean(draws), delta=0.01)
        self.assertAlmostEqual(predicted_sd[0], np.std(draws), delta=0.03)
        self.assertAlmostEqual(scores["EI"][0], np.maximum(draws - 1.5, 0).mean(), delta=0.01)

    def test_log_model_rejects_nonpositive_training_values(self):
        with self.assertRaises(ValueError):
            analysis.fit_model(np.array([[0.1], [0.2]]), np.array([1.0, 0.0]), "log_rbf", 1)

    def test_candidate_pool_is_reproducible_and_bounded(self):
        x = np.array([[0.0, 1.0], [0.5, 0.5]])
        y = np.array([2.0, 1.0])
        a = analysis.candidate_pool(x, y, 100, 17)
        np.testing.assert_array_equal(a, analysis.candidate_pool(x, y, 100, 17))
        self.assertTrue(np.all((a >= 0) & (a <= 1)))

    def test_replay_never_trains_on_current_or_future_observations(self):
        x = np.arange(10, dtype=float).reshape(-1, 1) / 10
        y = np.arange(10, dtype=float)
        original_fit = analysis.fit_model
        training_inputs = []

        def capture(x_train, y_train, kind, seed):
            training_inputs.append((x_train.copy(), y_train.copy()))
            return original_fit(x_train, y_train, kind, seed)

        with patch.object(analysis, "HYPERPARAMETER_TRIALS", 8), \
             patch.object(analysis, "REPLAY_CANDIDATES", 10), \
             patch.object(analysis, "fit_model", side_effect=capture):
            rmse, ranks, regrets = analysis.replay(x, y, 2)
        self.assertEqual(len(training_inputs), 8)
        for fold in range(4):
            for kind in range(2):
                train_x, train_y = training_inputs[fold * 2 + kind]
                np.testing.assert_array_equal(train_x, x[:6 + fold])
                np.testing.assert_array_equal(train_y, y[:6 + fold])
        self.assertEqual(len(ranks["rbf"]["EI"]), 4)
        self.assertEqual(len(regrets["rbf"]["EI"]), 4)
        self.assertTrue(all(np.isfinite(list(rmse.values()))))


if __name__ == "__main__":
    unittest.main()
