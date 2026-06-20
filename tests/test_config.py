import os
import unittest
from src.utils.config import get_config, Config

class TestConfig(unittest.TestCase):
    
    def test_config_loading(self):
        config = get_config()
        self.assertIsNotNone(config)
        self.assertIsInstance(config, Config)
        
        # Check some expected default keys from config.yaml
        raw_data_dir = config.get("paths.raw_data_dir")
        self.assertEqual(raw_data_dir, "data/raw")
        
        test_size = config.get("data.test_size")
        self.assertEqual(test_size, 0.2)
        
        lr_c = config.get("model.logistic_regression.C")
        self.assertEqual(lr_c, 1.0)
        
    def test_default_values(self):
        config = get_config()
        non_existent = config.get("non.existent.key", default="fallback")
        self.assertEqual(non_existent, "fallback")

if __name__ == "__main__":
    unittest.main()
