import unittest
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sentiment_analysis_model import SentimentModule
from src.utils.config import get_config

class TestClassImbalanceHandling(unittest.TestCase):
    
    def test_dynamic_k_neighbors_adjustment(self):
        # Instantiate model
        module = SentimentModule(use_smote=True)
        
        # Create heavily imbalanced dataset where minority class has only 2 samples
        # Class 0: 10 samples, Class 1: 10 samples, Class 2: 2 samples
        module.y_train = np.array([0]*10 + [1]*10 + [2]*2)
        
        # Create dummy TF-IDF feature matrix (22 samples, 5 features)
        module.X_train_tfidf = sp.csr_matrix(np.random.rand(22, 5))
        
        # Run balancing
        module._apply_smote()
        
        # Check that it successfully resampled and balanced the class labels to 10 each
        unique, counts = np.unique(module.y_train, return_counts=True)
        distribution = dict(zip(unique, counts))
        self.assertEqual(distribution[0], 10)
        self.assertEqual(distribution[1], 10)
        self.assertEqual(distribution[2], 10)
        
        # Check that all features are non-negative (clipped)
        self.assertTrue((module.X_train_tfidf.data >= 0).all())

if __name__ == "__main__":
    unittest.main()
