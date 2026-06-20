import unittest
import os
import json
from sentiment_analysis_model import SentimentModule
from src.preprocessing.slang import SlangNormalizer

class TestSlangNormalization(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Create a temp slang map file for isolated tests
        cls.temp_map_path = "tests/temp_slang_map.json"
        cls.test_map = {
            "lol": "laughing out loud",
            "btw": "by the way",
            "omg": "oh my god"
        }
        with open(cls.temp_map_path, "w", encoding="utf-8") as f:
            json.dump(cls.test_map, f)

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.temp_map_path):
            os.remove(cls.temp_map_path)

    def test_slang_normalizer_isolation(self):
        normalizer = SlangNormalizer(self.temp_map_path)
        
        # Test basic replacement
        self.assertEqual(normalizer.normalize("lol that is funny"), "laughing out loud that is funny")
        
        # Test punctuation preservation
        self.assertEqual(normalizer.normalize("lol!"), "laughing out loud!")
        self.assertEqual(normalizer.normalize("(btw)"), "(by the way)")
        
        # Test casing (casing is lowercased inside normalize because core is lowercasing)
        self.assertEqual(normalizer.normalize("LOL"), "laughing out loud")

    def test_sentiment_module_slang_integration(self):
        module = SentimentModule()
        module.slang_normalization = True
        # Set to use the real slang map from the project
        module.slang_map_path = "data/external/slang_map.json"
        module.slang_normalizer = SlangNormalizer(slang_map_path=module.slang_map_path)
        
        # Text with slang
        text = "This is lol and tbh it is great"
        cleaned = module.clean_text(text)
        
        # lol -> laughing out loud
        # tbh -> to be honest
        # After cleaning, stopwords like "is", "and", "it", "to", "be" are removed.
        # "laughing", "loud", "honest", "great" are preserved.
        self.assertIn("laughing", cleaned)
        self.assertIn("loud", cleaned)
        self.assertIn("honest", cleaned)

if __name__ == "__main__":
    unittest.main()
