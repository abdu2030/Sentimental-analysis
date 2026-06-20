import unittest
from sentiment_analysis_model import SentimentModule
from src.utils.config import get_config

class TestModelCalibration(unittest.TestCase):
    
    def test_calibration_configuration_sigmoid(self):
        config = get_config()
        # Set config override or verify defaults
        module = SentimentModule()
        module.build_model()
        
        # Verify the final estimator (CalibratedClassifierCV) is configured
        final_est = module.model.final_estimator
        self.assertEqual(final_est.method, "sigmoid")
        self.assertEqual(final_est.cv, 3)

if __name__ == "__main__":
    unittest.main()
