"""
Tests for the prediction analytics store (Commit 20).
"""
import time
import tempfile
import unittest
from src.monitoring.analytics import PredictionAnalyticsStore


def _fake_result(sentiment="Positive", score=0.9, confidence="High",
                 sarcasm=False, mode="ml_only", text="test text"):
    return {
        "text": text,
        "cleaned_text": text,
        "sentiment": sentiment,
        "score": score,
        "confidence": confidence,
        "probabilities": {"Positive": 0.9, "Neutral": 0.05, "Negative": 0.05},
        "mode": mode,
        "sarcasm_detected": sarcasm,
        "sarcasm_probability": 0.8 if sarcasm else 0.0,
    }


class TestPredictionAnalyticsStore(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.store = PredictionAnalyticsStore(db_path=self.tmp.name)

    def test_log_and_total(self):
        self.store.log(_fake_result("Positive"))
        self.store.log(_fake_result("Negative"))
        self.store.log(_fake_result("Neutral"))
        self.assertEqual(self.store.total_predictions(), 3)

    def test_sentiment_distribution(self):
        for _ in range(3):
            self.store.log(_fake_result("Positive"))
        for _ in range(2):
            self.store.log(_fake_result("Negative"))
        self.store.log(_fake_result("Neutral"))

        dist = self.store.sentiment_distribution()
        self.assertEqual(dist["Positive"], 3)
        self.assertEqual(dist["Negative"], 2)
        self.assertEqual(dist["Neutral"], 1)

    def test_confidence_distribution(self):
        self.store.log(_fake_result(confidence="High"))
        self.store.log(_fake_result(confidence="High"))
        self.store.log(_fake_result(confidence="Medium"))
        dist = self.store.confidence_distribution()
        self.assertEqual(dist["High"], 2)
        self.assertEqual(dist["Medium"], 1)

    def test_latency_percentiles(self):
        for ms in [10, 20, 30, 40, 100]:
            self.store.log(_fake_result(), latency_ms=ms)
        pcts = self.store.latency_percentiles()
        self.assertIsNotNone(pcts["p50"])
        self.assertIsNotNone(pcts["p95"])
        self.assertGreaterEqual(pcts["p95"], pcts["p50"])

    def test_latency_percentiles_empty(self):
        pcts = self.store.latency_percentiles()
        self.assertIsNone(pcts["p50"])
        self.assertIsNone(pcts["p95"])
        self.assertIsNone(pcts["p99"])

    def test_sarcasm_rate(self):
        self.store.log(_fake_result(sarcasm=True))
        self.store.log(_fake_result(sarcasm=False))
        self.store.log(_fake_result(sarcasm=False))
        rate = self.store.sarcasm_rate()
        self.assertAlmostEqual(rate, 1/3, places=3)

    def test_domain_filter(self):
        self.store.log(_fake_result(), domain="finance")
        self.store.log(_fake_result(), domain="finance")
        self.store.log(_fake_result(), domain="default")
        dist = self.store.sentiment_distribution(domain="finance")
        total = sum(dist.values())
        self.assertEqual(total, 2)

    def test_since_epoch_filter(self):
        # Log something first
        self.store.log(_fake_result("Positive"))
        # Set cutoff strictly after the first entry
        time.sleep(0.2)
        future_cutoff = time.time()
        time.sleep(0.2)
        # Log something newer
        self.store.log(_fake_result("Negative"))
        # Query only the newer one
        dist = self.store.sentiment_distribution(since_epoch=future_cutoff)
        self.assertEqual(dist.get("Negative", 0), 1)
        self.assertEqual(dist.get("Positive", 0), 0)

    def test_volume_over_time(self):
        self.store.log(_fake_result())
        self.store.log(_fake_result())
        vol = self.store.volume_over_time(bucket_seconds=3600)
        self.assertGreater(len(vol), 0)
        total_in_buckets = sum(v["count"] for v in vol)
        self.assertEqual(total_in_buckets, 2)

    def test_total_predictions_empty(self):
        self.assertEqual(self.store.total_predictions(), 0)


class TestAnalyticsAPIEndpoint(unittest.TestCase):
    """Integration test: verify /analytics/summary returns valid structure."""

    @classmethod
    def setUpClass(cls):
        import pandas as pd
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from src.api.app import app
        from tests.test_api import _get_mock_module

        cls.mock_module = _get_mock_module()
        cls.patcher = patch("src.api.model_loader.get_model", return_value=cls.mock_module)
        cls.patcher.start()
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.patcher.stop()

    def test_analytics_summary_endpoint(self):
        # Make a prediction first so there's data
        self.client.post("/predict", json={"text": "This is great!"})
        resp = self.client.get("/analytics/summary?hours=1")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("total_predictions", data)
        self.assertIn("sentiment_distribution", data)
        self.assertIn("confidence_distribution", data)
        self.assertIn("latency_percentiles_ms", data)
        self.assertIn("sarcasm_rate", data)
        self.assertIn("volume_over_time", data)

    def test_analytics_summary_all_time(self):
        resp = self.client.get("/analytics/summary?hours=0")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertGreaterEqual(data["total_predictions"], 0)


if __name__ == "__main__":
    unittest.main()
