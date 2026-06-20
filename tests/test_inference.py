import unittest
import pandas as pd
from sentiment_analysis_model import SentimentModule

class TestInference(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Setup a mini model to test inference without loading massive external datasets
        cls.module = SentimentModule(use_smote=False, use_transformer=False)
        cls.module._init_emoji_fallback()
        
        # Create dummy training dataframe with 30 samples (10 per class) to satisfy 5-fold CV
        cls.module.df = pd.DataFrame({
            "text": [
                "this is very good and positive",
                "this is awful and negative",
                "it is ok and neutral",
                "i love this positive",
                "i hate this negative",
                "just normal text neutral",
                "extremely positive and awesome day",
                "really negative and disappointing news",
                "neutral statement about nothing",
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
                "ordinary neutral item"
            ],
            "sentiment": [2, 0, 1] * 10
        })
        
        # Run minimal pipeline
        cls.module.preprocess()
        cls.module.vectorize()
        cls.module.build_model()
        cls.module.train()
        
    def test_prediction_keys(self):
        res = self.module.predict("this is good")
        self.assertIsNotNone(res)
        self.assertIn("sentiment", res)
        self.assertIn("score", res)
        self.assertIn("probabilities", res)
        self.assertIn("mode", res)
        self.assertIn("sarcasm_detected", res)
        
    def test_probabilities_sum_to_one(self):
        res = self.module.predict("some text")
        probs = res["probabilities"]
        total_prob = probs["Negative"] + probs["Neutral"] + probs["Positive"]
        self.assertAlmostEqual(total_prob, 1.0, places=3)
        
    def test_hybrid_emoji_inference(self):
        # Pred with positive emoji
        res = self.module.predict("this is ok 😍")
        # Should detect emoji and use hybrid mode
        self.assertEqual(res["mode"], "hybrid")
        self.assertGreater(len(res["emoji_tags"]), 0)
        self.assertEqual(res["emoji_tags"][0]["emoji"], "😍")

if __name__ == "__main__":
    unittest.main()
