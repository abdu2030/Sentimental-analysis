import unittest
import numpy as np
import pandas as pd
from sentiment_analysis_model import SentimentModule
from src.feature_engineering.domain_adaptation import DomainAdapter

class TestDomainAdaptation(unittest.TestCase):

    def test_domain_adapter_isolation(self):
        # Test with the real finance lexicon
        adapter = DomainAdapter(domain_name="finance", domains_dir="data/external/domains")
        
        # Verify word overrides are loaded
        self.assertGreater(len(adapter.word_overrides), 0)
        
        # Test feature extraction: "bullish growth" -> strong positive scores
        features = adapter.extract_features("bullish growth")
        self.assertGreater(features[0], 0.0)  # pos_sum > 0
        self.assertAlmostEqual(features[1], 0.0, places=5)  # neg_sum = 0
        
        # Test feature extraction: "bankruptcy lawsuit" -> negative scores
        neg_features = adapter.extract_features("bankruptcy lawsuit")
        self.assertAlmostEqual(neg_features[0], 0.0, places=5)  # pos_sum = 0
        self.assertGreater(neg_features[1], 0.0)  # neg_sum > 0
        
        # Test text with no domain words
        zero_features = adapter.extract_features("this is a normal sentence")
        self.assertTrue(np.allclose(zero_features, np.array([0.0, 0.0])))

    def test_domain_adapter_emoji_overrides(self):
        adapter = DomainAdapter(domain_name="finance", domains_dir="data/external/domains")
        emoji_map = {}
        adapter.apply_emoji_overrides(emoji_map)
        
        # Check that 📈 -> 0.9 and 📉 -> -0.9 were applied
        self.assertIn("📈", emoji_map)
        self.assertAlmostEqual(emoji_map["📈"], 0.9, places=5)
        self.assertIn("📉", emoji_map)
        self.assertAlmostEqual(emoji_map["📉"], -0.9, places=5)

    def test_sentiment_module_domain_integration(self):
        module = SentimentModule(use_smote=False, use_transformer=False)
        module.domain_name = "finance"
        
        # Re-init adapter with finance domain
        from src.feature_engineering.domain_adaptation import DomainAdapter
        module.domain_adapter = DomainAdapter(domain_name="finance", domains_dir="data/external/domains")
        
        module.df = pd.DataFrame({
            "text": [
                "bullish growth profit",
                "bankruptcy lawsuit loss",
                "neutral statement report",
                "upgrade revenue dividend",
                "downgrade bearish crash",
                "indifferent comment neutral",
                "great positive result",
                "terrible negative outcome",
                "standard procedure complete",
                "excellent market performance",
                "worst possible downgrade",
                "average daily operations",
                "fantastic bullish market",
                "horrible market crash loss",
                "regular quarterly report",
                "high dividend profit growth",
                "severe bankruptcy warning",
                "neutral analyst note quarterly",
                "great earnings positive result",
                "disastrous loss bearish mood",
                "factual report neutral stance",
                "very bullish upgrade today",
                "very bearish downgrade today",
                "balanced neutral outlook daily",
                "positive profit growth trend",
                "negative loss trend bearish",
                "ordinary neutral market day",
                "significant profit upgrade",
                "significant loss downgrade",
                "average neutral performance"
            ],
            "sentiment": [2, 0, 1] * 10
        })
        
        module.preprocess()
        module.vectorize()
        
        # The feature matrix should have 2 extra dims for domain lexicon features
        vocab_size = len(module.vectorizer.vocabulary_)
        expected_cols = vocab_size + 3 + 2  # tfidf + emoji_embeddings (3) + domain (2)
        self.assertEqual(module.X_train_tfidf.shape[1], expected_cols)
        
        # Test end-to-end prediction
        module.build_model()
        module.train()
        result = module.predict("bullish profit growth")
        self.assertIsNotNone(result)
        self.assertIn("probabilities", result)

if __name__ == "__main__":
    unittest.main()
