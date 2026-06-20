import unittest
from emoji_fallback import EmojiFallbackScorer

class TestEmojiFallbackScorer(unittest.TestCase):
    
    def setUp(self):
        self.scorer = EmojiFallbackScorer()
        
    def test_positive_emoji(self):
        # Smiling/heart emojis should have positive score
        score = self.scorer.score_emoji("😍")
        self.assertGreater(score, 0.0)
        
    def test_negative_emoji(self):
        # Angry/crying emojis should have negative score
        score = self.scorer.score_emoji("😡")
        self.assertLess(score, 0.0)
        
    def test_non_emoji_input(self):
        # Normal characters should be scored as 0.0
        score = self.scorer.score_emoji("A")
        self.assertEqual(score, 0.0)
        
    def test_log_functionality(self):
        self.scorer.clear_log()
        self.scorer.score_emoji("😊")
        log = self.scorer.get_fallback_log()
        self.assertEqual(len(log), 1)
        self.assertEqual(log[0]["emoji"], "😊")
        
        self.scorer.clear_log()
        self.assertEqual(len(self.scorer.get_fallback_log()), 0)

if __name__ == "__main__":
    unittest.main()
