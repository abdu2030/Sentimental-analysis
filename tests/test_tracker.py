import os
import unittest
import tempfile
from src.utils.tracker import ExperimentTracker

class TestExperimentTracker(unittest.TestCase):
    
    def setUp(self):
        # Use a temporary SQLite database for testing
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".db")
        self.tracker = ExperimentTracker(db_path=self.db_path)
        
    def tearDown(self):
        os.close(self.db_fd)
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
            
    def test_run_lifecycle(self):
        # 1. Start Run
        run_id = self.tracker.start_run("test_pipeline_run")
        self.assertIsNotNone(run_id)
        self.assertEqual(self.tracker.current_run_id, run_id)
        
        # 2. Log Parameters
        self.tracker.log_param("learning_rate", 0.01)
        self.tracker.log_params({"batch_size": 32, "epochs": 5})
        
        # 3. Log Metrics
        self.tracker.log_metric("accuracy", 0.925)
        self.tracker.log_metrics({"val_loss": 0.15, "f1_score": 0.912})
        
        # 4. End Run
        self.tracker.end_run(model_version="1.0.0", status="FINISHED")
        self.assertIsNone(self.tracker.current_run_id)
        
        # 5. Verify run history
        history = self.tracker.get_run_history()
        self.assertFalse(history.empty)
        self.assertEqual(len(history), 1)
        self.assertEqual(history.iloc[0]["run_name"], "test_pipeline_run")
        self.assertEqual(history.iloc[0]["learning_rate"], "0.01")
        self.assertEqual(history.iloc[0]["batch_size"], "32")
        self.assertEqual(float(history.iloc[0]["accuracy"]), 0.925)
        self.assertEqual(history.iloc[0]["model_version"], "1.0.0")
        self.assertEqual(history.iloc[0]["status"], "FINISHED")

if __name__ == "__main__":
    unittest.main()
