"""
Tests for async batch prediction endpoints (Commit 17).
"""
import time
import unittest
import pandas as pd
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.api.app import app

# Reuse the trained module helper from test_api
from tests.test_api import _get_mock_module


class TestAsyncBatchEndpoints(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Build the mock module once so the batch worker doesn't retrain on each call
        cls.mock_module = _get_mock_module()
        cls.patcher = patch("src.api.model_loader.get_model", return_value=cls.mock_module)
        cls.patcher.start()
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.patcher.stop()

    def test_submit_async_batch_returns_202(self):
        resp = self.client.post("/predict/batch/async", json={
            "texts": ["I love this!", "I hate this!", "Just ok."]
        })
        self.assertEqual(resp.status_code, 202)
        data = resp.json()
        self.assertIn("job_id", data)
        self.assertEqual(data["status"], "queued")
        self.assertEqual(data["text_count"], 3)

    def test_poll_job_not_found(self):
        resp = self.client.get("/predict/batch/jobs/does-not-exist")
        self.assertEqual(resp.status_code, 404)

    def test_submit_and_poll_until_done(self):
        # Submit a job
        submit_resp = self.client.post("/predict/batch/async", json={
            "texts": [
                "This is an amazing product!",
                "Absolutely terrible service.",
                "The quality is acceptable.",
                "Loved every moment of it.",
                "Would not recommend this."
            ]
        })
        self.assertEqual(submit_resp.status_code, 202)
        job_id = submit_resp.json()["job_id"]

        # Poll until DONE or timeout (120s — worker may need to train)
        deadline = time.time() + 120
        final_status = None
        while time.time() < deadline:
            poll_resp = self.client.get(f"/predict/batch/jobs/{job_id}")
            self.assertEqual(poll_resp.status_code, 200)
            final_status = poll_resp.json()["status"]
            if final_status in ("done", "failed"):
                break
            time.sleep(1)

        self.assertEqual(final_status, "done")

        # Verify results structure
        poll_data = self.client.get(f"/predict/batch/jobs/{job_id}").json()
        self.assertEqual(poll_data["done_count"], 5)
        self.assertIsInstance(poll_data["results"], list)
        self.assertIsNotNone(poll_data["latency_ms"])
        for result in poll_data["results"]:
            self.assertIn("sentiment", result)
            self.assertIn("probabilities", result)


if __name__ == "__main__":
    unittest.main()
