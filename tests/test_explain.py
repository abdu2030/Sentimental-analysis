import unittest
import pandas as pd
from sentiment_analysis_model import SentimentModule
from src.evaluation.explain import PerturbationExplainer

class TestExplainabilityModule(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.module = SentimentModule(use_smote=False, use_transformer=False)
        cls.module._init_emoji_fallback()
        
        # Create dummy training dataframe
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
        
    def test_explain_output_structure(self):
        explainer = PerturbationExplainer(self.module)
        res = explainer.explain("this is a very good and positive test")
        
        self.assertIsNotNone(res)
        self.assertIn("predicted_sentiment", res)
        self.assertIn("attributions", res)
        self.assertTrue(len(res["attributions"]) > 0)
        
        # Verify that word and score are returned in attributions list of tuples
        first_attr = res["attributions"][0]
        self.assertIsInstance(first_attr, tuple)
        self.assertIsInstance(first_attr[0], str)
        self.assertIsInstance(first_attr[1], float)

if __name__ == "__main__":
    unittest.main()
