import unittest
from src.training.tune import tune_hyperparameters

class TestHyperparameterTuning(unittest.TestCase):
    
    def test_tuning_runs_successfully(self):
        # Run 2 quick trials on a tiny sample size of 60 to verify execution
        best_params, best_val = tune_hyperparameters(n_trials=2, sample_size=60)
        self.assertIsNotNone(best_params)
        self.assertIn("lr_c", best_params)
        self.assertIn("nb_alpha", best_params)
        self.assertIn("svc_c", best_params)
        self.assertGreater(best_val, 0.0)

if __name__ == "__main__":
    unittest.main()
