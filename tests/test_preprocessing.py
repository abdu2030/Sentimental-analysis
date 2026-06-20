import unittest
from sentiment_analysis_model import SentimentModule

class TestPreprocessing(unittest.TestCase):
    
    def setUp(self):
        # We can instantiate SentimentModule with default values
        # Since we downloaded the Emoji CSV, it will load it successfully
        self.module = SentimentModule()
        
    def test_lowercase(self):
        self.assertEqual(self.module._step_lowercase("HELLO WORLD"), "hello world")
        
    def test_remove_urls(self):
        text = "Check this out http://example.com/test and www.google.com"
        self.assertEqual(self.module._step_remove_urls(text).strip(), "Check this out  and")
        
    def test_remove_mentions(self):
        text = "Hello @username how are you"
        self.assertEqual(self.module._step_remove_mentions(text).strip(), "Hello  how are you")
        
    def test_remove_hashtags(self):
        text = "Loving the weather #sunshine #happyday"
        self.assertEqual(self.module._step_remove_hashtags(text).strip(), "Loving the weather")
        
    def test_remove_punctuation_digits(self):
        text = "Hello, World! 123."
        self.assertEqual(self.module._step_remove_punctuation_digits(text).strip(), "Hello World")
        
    def test_remove_stopwords(self):
        words = ["the", "quick", "brown", "fox", "and", "the", "lazy", "dog"]
        # 'the' and 'and' are stopwords
        filtered = self.module._step_remove_stopwords(words)
        self.assertNotIn("the", filtered)
        self.assertNotIn("and", filtered)
        self.assertIn("quick", filtered)
        
    def test_lemmatize(self):
        words = ["running", "cats", "better"]
        lemmatized = self.module._step_lemmatize(words)
        self.assertEqual(lemmatized[1], "cat")  # cats -> cat
        
    def test_clean_text_integration(self):
        raw_text = "Check this out @friend! Emojis are awesome 😍 http://example.com"
        cleaned = self.module.clean_text(raw_text)
        # Should demojize 😍 -> "smiling face with heart eyes"
        # Should remove mentions, urls, punctuation, and lowercase everything
        self.assertIn("smiling face heart eye", cleaned)
        self.assertNotIn("friend", cleaned)
        self.assertNotIn("http", cleaned)

if __name__ == "__main__":
    unittest.main()
