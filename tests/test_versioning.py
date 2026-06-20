import os
import unittest
import tempfile
from src.utils.versioning import ModelRegistry

class TestModelRegistry(unittest.TestCase):
    
    def setUp(self):
        # Create a temp file for the sqlite db
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".db")
        self.registry = ModelRegistry(db_path=self.db_path)
        
    def tearDown(self):
        os.close(self.db_fd)
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
            
    def test_registry_operations(self):
        # 1. Register a model
        success = self.registry.register_model(
            version="1.0.0",
            model_path="models/trained/model_v1.0.0.joblib",
            vectorizer_path="models/trained/vectorizer_v1.0.0.joblib",
            metadata={"accuracy": 0.85, "framework": "scikit-learn"}
        )
        self.assertTrue(success)
        
        # 2. Get latest version
        latest = self.registry.get_latest_version()
        self.assertEqual(latest, "1.0.0")
        
        # 3. Check paths
        paths = self.registry.get_version_paths("1.0.0")
        self.assertIsNotNone(paths)
        self.assertEqual(paths[0], "models/trained/model_v1.0.0.joblib")
        
        # 4. Set and get active version
        active_before = self.registry.get_active_version()
        self.assertIsNone(active_before)
        
        set_active = self.registry.set_active_version("1.0.0")
        self.assertTrue(set_active)
        
        active_after = self.registry.get_active_version()
        self.assertIsNotNone(active_after)
        self.assertEqual(active_after[0], "1.0.0")
        self.assertEqual(active_after[1], "models/trained/model_v1.0.0.joblib")
        
        # 5. List models
        models = self.registry.list_models()
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["version"], "1.0.0")
        self.assertTrue(models[0]["is_active"])
        self.assertEqual(models[0]["metadata"]["framework"], "scikit-learn")

if __name__ == "__main__":
    unittest.main()
