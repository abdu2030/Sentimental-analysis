"""
Tests for the model performance monitoring module (Commit 22).
"""
import tempfile
import unittest

from src.monitoring.analytics import PredictionAnalyticsStore
from src.monitoring.performance import (
    LabelFeedbackStore, PerformanceMonitor, _precision_recall_f1,
)


def _make_analytics_store():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    return PredictionAnalyticsStore(db_path=tmp.name)


def _make_label_store():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    return LabelFeedbackStore(db_path=tmp.name)


def _fake_result(sentiment="Positive", score=0.9, confidence="High"):
    return {
        "text": "test text",
        "cleaned_text": "test text",
        "sentiment": sentiment,
        "score": score,
        "confidence": confidence,
        "probabilities": {"Positive": 0.9, "Neutral": 0.05, "Negative": 0.05},
        "mode": "ml_only",
        "sarcasm_detected": False,
        "sarcasm_probability": 0.0,
    }


class TestPrecisionRecallF1(unittest.TestCase):

    def test_perfect_classifier(self):
        labels = ["Positive", "Neutral", "Negative"]
        y = ["Positive", "Neutral", "Negative"] * 5
        metrics = _precision_recall_f1(y, y, labels)
        for label in labels:
            self.assertAlmostEqual(metrics[label]["precision"], 1.0)
            self.assertAlmostEqual(metrics[label]["recall"], 1.0)
            self.assertAlmostEqual(metrics[label]["f1"], 1.0)
        self.assertAlmostEqual(metrics["macro_avg"]["f1"], 1.0)

    def test_all_wrong_classifier(self):
        labels = ["Positive", "Neutral", "Negative"]
        y_true = ["Positive"] * 10
        y_pred = ["Negative"] * 10
        metrics = _precision_recall_f1(y_true, y_pred, labels)
        # Positive: precision=0 (predicted nothing), recall=0
        self.assertEqual(metrics["Positive"]["recall"], 0.0)
        self.assertEqual(metrics["Negative"]["precision"], 0.0)

    def test_macro_average_keys_present(self):
        labels = ["Positive", "Neutral", "Negative"]
        y = ["Positive", "Neutral", "Negative"] * 3
        metrics = _precision_recall_f1(y, y, labels)
        for key in ("macro_avg", "weighted_avg", "micro_avg"):
            self.assertIn(key, metrics)
            self.assertIn("f1", metrics[key])

    def test_support_counts(self):
        labels = ["Positive", "Neutral", "Negative"]
        y = ["Positive"] * 6 + ["Neutral"] * 3 + ["Negative"] * 1
        metrics = _precision_recall_f1(y, y, labels)
        self.assertEqual(metrics["Positive"]["support"], 6)
        self.assertEqual(metrics["Neutral"]["support"], 3)
        self.assertEqual(metrics["Negative"]["support"], 1)


class TestLabelFeedbackStore(unittest.TestCase):

    def setUp(self):
        self.store = _make_label_store()

    def test_submit_and_count(self):
        self.store.submit("abc123", "Positive", "Positive")
        self.store.submit("def456", "Negative", "Neutral")
        self.assertEqual(self.store.count(), 2)

    def test_duplicate_returns_false(self):
        result1 = self.store.submit("abc123", "Positive", "Positive")
        result2 = self.store.submit("abc123", "Positive", "Negative")
        self.assertTrue(result1)
        self.assertFalse(result2)
        self.assertEqual(self.store.count(), 1)  # Still only 1 entry

    def test_fetch_all_returns_correct_fields(self):
        self.store.submit("h1", "Positive", "Positive")
        self.store.submit("h2", "Negative", "Neutral")
        rows = self.store.fetch_all()
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertIn("text_hash", row)
            self.assertIn("predicted", row)
            self.assertIn("ground_truth", row)

    def test_empty_store(self):
        self.assertEqual(self.store.count(), 0)
        self.assertEqual(self.store.fetch_all(), [])


class TestPerformanceMonitor(unittest.TestCase):

    def setUp(self):
        self.analytics = _make_analytics_store()
        self.labels    = _make_label_store()
        self.monitor   = PerformanceMonitor(self.analytics, self.labels)

    def _log(self, sentiment):
        self.analytics.log(_fake_result(sentiment))

    def test_summary_no_labels(self):
        self._log("Positive")
        self._log("Negative")
        result = self.monitor.summary(window_hours=0)
        self.assertFalse(result["has_ground_truth"])
        self.assertIsNone(result["classification_metrics"])
        self.assertIsNone(result["accuracy"])
        self.assertIn("total_predictions", result)
        self.assertEqual(result["total_predictions"], 2)

    def test_summary_with_labels(self):
        self._log("Positive")
        self.labels.submit("h1", "Positive", "Positive")
        self.labels.submit("h2", "Negative", "Neutral")
        result = self.monitor.summary(window_hours=0)
        self.assertTrue(result["has_ground_truth"])
        self.assertIsNotNone(result["classification_metrics"])
        self.assertIsNotNone(result["accuracy"])
        self.assertEqual(result["labelled_sample_count"], 2)
        # 1/2 correct
        self.assertAlmostEqual(result["accuracy"], 0.5)

    def test_perfect_accuracy(self):
        for sentiment in ["Positive", "Neutral", "Negative"] * 4:
            self._log(sentiment)
            self.labels.submit(f"h_{sentiment}_{id(sentiment)}", sentiment, sentiment)
        result = self.monitor.summary(window_hours=0)
        self.assertAlmostEqual(result["accuracy"], 1.0)

    def test_mean_confidence_score(self):
        for _ in range(5):
            self.analytics.log(_fake_result(), latency_ms=10.0)
        score = self.monitor.mean_confidence_score(window_hours=0)
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_summary_keys_present(self):
        result = self.monitor.summary(window_hours=0)
        expected_keys = [
            "window_hours", "total_predictions", "sentiment_distribution",
            "confidence_distribution", "latency_percentiles_ms",
            "sarcasm_rate", "has_ground_truth",
        ]
        for key in expected_keys:
            self.assertIn(key, result)


class TestPerformanceAPIEndpoints(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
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

    def test_performance_endpoint_returns_200(self):
        resp = self.client.get("/monitoring/performance?hours=24")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("total_predictions", data)
        self.assertIn("has_ground_truth", data)

    def test_label_endpoint_inserts(self):
        resp = self.client.post(
            "/monitoring/label",
            params={
                "text_hash":    "aabbccdd",
                "predicted":    "Positive",
                "ground_truth": "Positive",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("inserted", data)
        self.assertIn("total_labels", data)

    def test_label_endpoint_duplicate(self):
        self.client.post(
            "/monitoring/label",
            params={
                "text_hash":    "unique-hash-xyz",
                "predicted":    "Negative",
                "ground_truth": "Neutral",
            },
        )
        resp = self.client.post(
            "/monitoring/label",
            params={
                "text_hash":    "unique-hash-xyz",
                "predicted":    "Negative",
                "ground_truth": "Neutral",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["inserted"])


if __name__ == "__main__":
    unittest.main()
