import unittest
from sentiment_analysis_model import SentimentModule
from src.preprocessing.negation import NegationHandler

class TestNegationHandling(unittest.TestCase):
    
    def test_negation_handler_isolation(self):
        handler = NegationHandler(prefix="not_", window_size=3)
        
        # Test basic negation
        text = "I do not like this model"
        # "not" is a negation word. "like", "this", "model" are inside window of 3.
        # "do" is before "not".
        self.assertEqual(handler.handle_negation(text), "I do not not_like not_this not_model")
        
        # Test window size limit
        # window_size = 3, so only 3 words after negation are prefixed.
        text2 = "I do not like this model at all"
        self.assertEqual(handler.handle_negation(text2), "I do not not_like not_this not_model at all")
        
        # Test adversative conjunction reset
        text3 = "I did not like it but it is okay"
        self.assertEqual(handler.handle_negation(text3), "I did not not_like not_it but it is okay")
        
        # Test clause boundary reset (punctuation)
        text4 = "It is not good, however, we can try"
        self.assertEqual(handler.handle_negation(text4), "It is not not_good, however, we can try")

    def test_sentiment_module_negation_integration(self):
        # Instantiate module with negation_handling forced to True
        module = SentimentModule()
        module.negation_handling = True
        module.negation_handler = NegationHandler(prefix="not_")
        
        # Test clean_text with negation handling
        text = "This is not very good."
        cleaned = module.clean_text(text)
        
        # Negation: "not" -> following words "very", "good" prefixed with "not_"
        # But wait! Stop words are removed!
        # "very" is a stopword. Let's see: clean_text removes stopwords.
        # If "very" is prefixed with "not_", it becomes "not_very".
        # Let's check if "not_very" is in NLTK stop words list. No, it is not!
        # So "not_very" will be preserved, and "not_good" will also be preserved.
        # So cleaned should contain "not_very" and "not_good".
        self.assertIn("not_very", cleaned)
        self.assertIn("not_good", cleaned)

if __name__ == "__main__":
    unittest.main()
