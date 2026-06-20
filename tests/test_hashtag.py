import unittest
from sentiment_analysis_model import SentimentModule
from src.feature_engineering.hashtag import HashtagParser

class TestHashtagParsing(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Initialize parser (pre-downloads NLTK corpus if needed)
        cls.parser = HashtagParser()

    def test_hashtag_parser_isolation(self):
        # 1. CamelCase splitting
        self.assertEqual(self.parser.split_hashtag("#GreatDay"), "Great Day")
        self.assertEqual(self.parser.split_hashtag("#NLPModel"), "NLP Model")
        
        # 2. Lowercase splitting (dictionary-based)
        # "badnews" -> "bad news"
        self.assertEqual(self.parser.split_hashtag("#badnews").lower(), "bad news")
        
        # 3. Parse and replace inside text
        text = "This is some #badnews today! #HappyDay"
        replaced = self.parser.parse_and_replace(text)
        self.assertIn("bad news", replaced.lower())
        self.assertIn("Happy Day", replaced)
        self.assertNotIn("#badnews", replaced)

    def test_sentiment_module_hashtag_integration(self):
        module = SentimentModule()
        module.parse_hashtags = True
        module.hashtag_parser = self.parser
        
        text = "Some #badnews happened."
        cleaned = module.clean_text(text)
        
        # "#badnews" -> "bad news" -> after stopwords: "bad", "news"
        # "happened" -> after stopwords: "happened"
        self.assertIn("bad", cleaned)
        self.assertIn("news", cleaned)
        self.assertIn("happened", cleaned)

if __name__ == "__main__":
    unittest.main()
