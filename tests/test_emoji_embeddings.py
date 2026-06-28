import unittest
import numpy as np
import pandas as pd
from sentiment_analysis_model import SentimentModule
from src.feature_engineering.emoji_embeddings import EmojiEmbedder

class TestEmojiEmbeddings(unittest.TestCase):
    
    def test_emoji_embedder_isolation(self):
        embedder = EmojiEmbedder(csv_path=None) # No CSV path, relies on fallback if provided
        
        # Test text with no emojis
        self.assertTrue(np.allclose(embedder.extract_features("no emojis here"), np.array([0.0, 0.0, 0.0])))
        
        # Mock fallback scorer to test fallback logic
        class MockFallback:
            def score_emoji(self, char):
                if char == "😍":
                    return 0.8
                elif char == "😢":
                    return -0.6
                return 0.0
                
        embedder.emoji_fallback = MockFallback()
        
        # Test positive emoji fallback vector: [0.8, 0.2, 0.0]
        pos_vec = embedder.get_emoji_vector("😍")
        self.assertTrue(np.allclose(pos_vec, np.array([0.8, 0.2, 0.0])))
        
        # Test negative emoji fallback vector: [0.0, 0.4, 0.6]
        neg_vec = embedder.get_emoji_vector("😢")
        self.assertTrue(np.allclose(neg_vec, np.array([0.0, 0.4, 0.6])))
        
        # Test average of multiple emojis
        text = "Hello 😍 😢"
        avg_vec = embedder.extract_features(text)
        expected = np.array([0.4, 0.3, 0.3]) # Mean of [0.8, 0.2, 0.0] and [0.0, 0.4, 0.6]
        self.assertTrue(np.allclose(avg_vec, expected))

    def test_sentiment_module_emoji_embeddings_integration(self):
        module = SentimentModule(use_smote=False, use_transformer=False)
        module.use_emoji_embeddings = True
        
        # Create small mock dataset
        module.df = pd.DataFrame({
            "text": [
                "I love this 😍",
                "I hate this 😢",
                "Just plain text without emojis",
                "So happy 😊",
                "So sad 😭",
                "Indifferent statement neutral",
                "great experience positive",
                "terrible result negative",
                "standard procedure neutral",
                "so glad positive",
                "so sad negative",
                "indifferent opinion neutral",
                "fantastic positive vibe",
                "horrible negative outcome",
                "unbiased view neutral comment",
                "excellent work positive rating",
                "worst experience negative service",
                "factual information neutral data",
                "delightful positive choice",
                "unpleasant negative feedback",
                "middle ground neutral standpoint",
                "highly recommend positive feedback",
                "disastrous negative situation",
                "average quality neutral performance",
                "beautiful positive environment",
                "ugly negative appearance",
                "ordinary neutral item",
                "so cool positive",
                "so bad negative",
                "normal day neutral"
            ],
            "sentiment": [2, 0, 1] * 10
        })
        
        # Run minimal pipeline
        module.preprocess()
        module.vectorize()
        
        # Verify that training matrices have AT LEAST the extra 3 emoji embedding dimensions.
        # Domain adaptation may append additional lexicon feature columns, so we use >=.
        vocab_size = len(module.vectorizer.vocabulary_)
        self.assertGreaterEqual(module.X_train_tfidf.shape[1], vocab_size + 3)
        self.assertGreaterEqual(module.X_test_tfidf.shape[1], vocab_size + 3)
        # Both train and test must have the same number of columns
        self.assertEqual(module.X_train_tfidf.shape[1], module.X_test_tfidf.shape[1])
        
        # Verify predict works with emoji embeddings enabled
        module.build_model()
        module.train()
        pred = module.predict("I love this 😍")
        self.assertIsNotNone(pred)
        self.assertIn("probabilities", pred)

if __name__ == "__main__":
    unittest.main()
