"""
Tests for the FastAPI REST API endpoints.
Uses FastAPI TestClient to test all endpoints without starting a real server.
"""
import unittest
import pandas as pd
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from src.api.app import app

# ── Fixtures ──────────────────────────────────────────────────────────────────
def _make_mock_module():
    """Create a fully mocked SentimentModule for API tests."""
    from sentiment_analysis_model import SentimentModule
    module = SentimentModule(use_smote=False, use_transformer=False)
    module._init_emoji_fallback()

    # Train on minimal data
    module.df = pd.DataFrame({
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
    module.preprocess()
    module.vectorize()
    module.build_model()
    module.train()
    return module

# Create mock module once for all tests
_mock_module = None

def _get_mock_module():
    global _mock_module
    if _mock_module is None:
        _mock_module = _make_mock_module()
    return _mock_module


class TestAPIEndpoints(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Patch model_loader.get_model to return a pre-trained module
        cls.patcher = patch("src.api.model_loader.get_model", side_effect=_get_mock_module)
        cls.patcher.start()
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.patcher.stop()

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("model_loaded", data)
        self.assertIn("version", data)

    def test_predict_positive(self):
        resp = self.client.post("/predict", json={"text": "This is amazing and wonderful!"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("sentiment", data)
        self.assertIn("probabilities", data)
        self.assertIn("score", data)
        self.assertIn("confidence", data)
        self.assertIn(data["sentiment"], ["Positive", "Neutral", "Negative", "Ambiguous"])

    def test_predict_negative(self):
        resp = self.client.post("/predict", json={"text": "This is terrible and horrible!"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("sentiment", data)

    def test_predict_empty_text_rejected(self):
        resp = self.client.post("/predict", json={"text": ""})
        self.assertEqual(resp.status_code, 422)  # Pydantic validation error

    def test_batch_predict(self):
        resp = self.client.post("/predict/batch", json={
            "texts": [
                "I love this product!",
                "I hate this product!",
                "It is okay I guess."
            ]
        })
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["count"], 3)
        self.assertIn("latency_ms", data)
        self.assertEqual(len(data["results"]), 3)

    def test_batch_predict_empty_list_rejected(self):
        resp = self.client.post("/predict/batch", json={"texts": []})
        self.assertEqual(resp.status_code, 422)

    def test_explain_endpoint(self):
        resp = self.client.post("/explain", json={"text": "This is a great positive experience!"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("predicted_sentiment", data)
        self.assertIn("attributions", data)
        self.assertIsInstance(data["attributions"], list)
        if data["attributions"]:
            first = data["attributions"][0]
            self.assertIn("word", first)
            self.assertIn("score", first)


if __name__ == "__main__":
    unittest.main()
