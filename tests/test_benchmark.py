import os
import json
import unittest
from pathlib import Path
from src.evaluation.benchmark import generate_benchmark_data, run_benchmark_suite, RESULTS_FILE


class TestBenchmarkSuite(unittest.TestCase):

    def test_generate_benchmark_data(self):
        train_df, test_df = generate_benchmark_data(num_samples=50)
        self.assertEqual(len(train_df), 40)
        self.assertEqual(len(test_df), 10)
        self.assertIn("text", train_df.columns)
        self.assertIn("sentiment", train_df.columns)

    def test_run_benchmark_suite(self):
        # Run a small benchmark suite for testing speed
        results = run_benchmark_suite(num_samples=80)
        self.assertIn("timestamp", results)
        self.assertIn("models", results)
        self.assertIn("classical", results["models"])
        self.assertIn("transformer", results["models"])
        
        # Verify JSON export
        self.assertTrue(RESULTS_FILE.exists())
        with open(RESULTS_FILE) as f:
            data = json.load(f)
            self.assertEqual(data["num_train_samples"], 64)
            self.assertEqual(data["num_test_samples"], 16)


if __name__ == "__main__":
    unittest.main()
