"""
Tests for the model persistence service (Commit 18).
"""
import os
import shutil
import tempfile
import unittest
import pandas as pd
from src.serving.model_persistence import (
    save_pipeline, load_pipeline, list_saved_pipelines,
    ModelPersistenceService, BUNDLE_VERSION
)


def _make_trained_module():
    from sentiment_analysis_model import SentimentModule
    module = SentimentModule(use_smote=False, use_transformer=False)
    module._init_emoji_fallback()
    module.df = pd.DataFrame({
        "text": [
            "really good positive experience",
            "really bad negative experience",
            "just okay neutral experience",
            "amazing positive outcome",
            "terrible negative outcome",
            "neutral average outcome",
            "love this positive",
            "hate this negative",
            "indifferent neutral",
            "great positive",
            "awful negative",
            "mediocre neutral",
            "fantastic positive",
            "horrible negative",
            "ordinary neutral",
            "brilliant positive",
            "dreadful negative",
            "passable neutral",
            "superb positive",
            "abysmal negative",
            "so-so neutral",
            "excellent positive",
            "poor negative",
            "moderate neutral",
            "wonderful positive",
            "disappointing negative",
            "acceptable neutral",
            "incredible positive",
            "dreadful negative option",
            "plain neutral view"
        ],
        "sentiment": [2, 0, 1] * 10
    })
    module.preprocess()
    module.vectorize()
    module.build_model()
    module.train()
    return module


class TestModelPersistence(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.module = _make_trained_module()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_save_creates_file(self):
        path = os.path.join(self.tmp_dir, "test_pipeline.joblib")
        returned = save_pipeline(self.module, path=path)
        self.assertEqual(returned, path)
        self.assertTrue(os.path.exists(path))

    def test_load_restores_inference(self):
        path = os.path.join(self.tmp_dir, "test_pipeline.joblib")
        save_pipeline(self.module, path=path)
        restored = load_pipeline(path)
        # Should be able to predict without retraining
        result = restored.predict("this is a positive statement")
        self.assertIsNotNone(result)
        self.assertIn("sentiment", result)
        self.assertIn("probabilities", result)

    def test_save_untrained_raises(self):
        from sentiment_analysis_model import SentimentModule
        empty = SentimentModule(use_smote=False, use_transformer=False)
        with self.assertRaises(RuntimeError):
            save_pipeline(empty, path=os.path.join(self.tmp_dir, "bad.joblib"))

    def test_load_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_pipeline(os.path.join(self.tmp_dir, "nonexistent.joblib"))

    def test_bundle_version_check(self):
        import joblib
        path = os.path.join(self.tmp_dir, "bad_version.joblib")
        save_pipeline(self.module, path=path)
        bundle = joblib.load(path)
        bundle["version"] = "0.0.0"  # Corrupt the version
        joblib.dump(bundle, path)
        with self.assertRaises(ValueError):
            load_pipeline(path)

    def test_integrity_hash_check(self):
        import joblib
        path = os.path.join(self.tmp_dir, "bad_hash.joblib")
        save_pipeline(self.module, path=path)
        bundle = joblib.load(path)
        bundle["pipeline_hash"] = "deadbeef" * 8  # Corrupt the hash
        joblib.dump(bundle, path)
        with self.assertRaises(ValueError):
            load_pipeline(path)

    def test_list_saved_pipelines(self):
        for i in range(3):
            path = os.path.join(self.tmp_dir, f"pipeline_{i}.joblib")
            save_pipeline(self.module, path=path)
        results = list_saved_pipelines(directory=self.tmp_dir)
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertIn("version", r)
            self.assertEqual(r["version"], BUNDLE_VERSION)

    def test_persistence_service_save_and_load_latest(self):
        svc = ModelPersistenceService()
        # Override paths to use temp dir
        import pathlib
        svc.LATEST_PATH = pathlib.Path(self.tmp_dir) / "latest.joblib"
        from src.serving import model_persistence
        original_dir = model_persistence.MODELS_DIR
        model_persistence.MODELS_DIR = pathlib.Path(self.tmp_dir)

        try:
            path = svc.save(self.module, label="test")
            self.assertTrue(os.path.exists(path))
            self.assertTrue(svc.LATEST_PATH.exists())
            restored = load_pipeline(str(svc.LATEST_PATH))
            result = restored.predict("positive happy good")
            self.assertIsNotNone(result)
        finally:
            model_persistence.MODELS_DIR = original_dir


if __name__ == "__main__":
    unittest.main()
