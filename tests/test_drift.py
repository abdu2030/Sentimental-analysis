"""
Tests for the data drift detection module (Commit 21).
"""
import tempfile
import unittest
import numpy as np
import pandas as pd
from src.monitoring.analytics import PredictionAnalyticsStore
from src.monitoring.drift import (
    compute_psi, compute_kl_divergence, compute_chi_squared,
    DriftDetector, DriftReport,
    PSI_WARNING, PSI_MODERATE, PSI_SEVERE
)


def _make_trained_module():
    from sentiment_analysis_model import SentimentModule
    module = SentimentModule(use_smote=False, use_transformer=False)
    module._init_emoji_fallback()
    module.df = pd.DataFrame({
        "text": [
            "really great positive", "really bad negative", "just okay neutral",
            "amazing positive", "terrible negative", "neutral average",
            "love positive", "hate negative", "indifferent neutral",
            "great positive", "awful negative", "mediocre neutral",
            "fantastic positive", "horrible negative", "ordinary neutral",
            "brilliant positive", "dreadful negative", "passable neutral",
            "superb positive", "abysmal negative", "so-so neutral",
            "excellent positive", "poor negative", "moderate neutral",
            "wonderful positive", "disappointing negative", "acceptable neutral",
            "incredible positive", "dreadful negative option", "plain neutral"
        ],
        "sentiment": [2, 0, 1] * 10
    })
    module.preprocess()
    module.vectorize()
    module.build_model()
    module.train()
    return module


class TestPSI(unittest.TestCase):

    def test_identical_distributions_zero_psi(self):
        data = np.random.uniform(0, 1, 200)
        psi = compute_psi(data, data)
        self.assertAlmostEqual(psi, 0.0, places=3)

    def test_shifted_distribution_high_psi(self):
        ref  = np.zeros(200)          # All low scores
        live = np.ones(200)           # All high scores — maximally shifted
        psi  = compute_psi(ref, live)
        self.assertGreater(psi, PSI_SEVERE)

    def test_empty_returns_zero(self):
        self.assertEqual(compute_psi(np.array([]), np.array([0.5])), 0.0)
        self.assertEqual(compute_psi(np.array([0.5]), np.array([])), 0.0)

    def test_moderate_shift(self):
        np.random.seed(42)
        ref  = np.random.beta(2, 5, 500)   # Mostly low scores
        live = np.random.beta(5, 2, 500)   # Mostly high scores — significant shift
        psi  = compute_psi(ref, live)
        self.assertGreater(psi, PSI_WARNING)


class TestKLDivergence(unittest.TestCase):

    def test_identical_distributions_zero_kl(self):
        p = {"A": 0.5, "B": 0.5}
        kl = compute_kl_divergence(p, p)
        self.assertAlmostEqual(kl, 0.0, places=5)

    def test_asymmetry(self):
        p = {"A": 0.9, "B": 0.1}
        q = {"A": 0.5, "B": 0.5}
        kl_pq = compute_kl_divergence(p, q)
        kl_qp = compute_kl_divergence(q, p)
        self.assertNotAlmostEqual(kl_pq, kl_qp, places=3)

    def test_missing_label_handled(self):
        p = {"A": 0.8, "B": 0.2}
        q = {"A": 1.0}
        kl = compute_kl_divergence(p, q)
        self.assertGreater(kl, 0.0)


class TestChiSquared(unittest.TestCase):

    def test_identical_counts_high_pvalue(self):
        ref  = {"Positive": 100, "Negative": 100, "Neutral": 100}
        live = {"Positive": 100, "Negative": 100, "Neutral": 100}
        stat, pval = compute_chi_squared(ref, live)
        self.assertAlmostEqual(stat, 0.0, places=3)
        self.assertGreater(pval, 0.05)

    def test_very_different_distributions_low_pvalue(self):
        ref  = {"Positive": 100, "Negative": 100, "Neutral": 100}
        live = {"Positive":   1, "Negative": 298, "Neutral":   1}
        _, pval = compute_chi_squared(ref, live)
        self.assertLess(pval, 0.05)

    def test_empty_returns_zero(self):
        stat, pval = compute_chi_squared({}, {})
        self.assertEqual(stat, 0.0)
        self.assertEqual(pval, 1.0)


class TestDriftDetector(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.store = PredictionAnalyticsStore(db_path=tmp.name)
        np.random.seed(0)
        self.ref_pos = np.random.beta(5, 2, 200).tolist()
        self.ref_neg = np.random.beta(2, 5, 200).tolist()
        self.ref_neu = np.random.beta(3, 3, 200).tolist()
        self.detector = DriftDetector({
            "pos_probs": self.ref_pos,
            "neg_probs": self.ref_neg,
            "neu_probs": self.ref_neu,
            "label_counts": {"Positive": 100, "Negative": 60, "Neutral": 40},
        })

    def _log_n(self, n, sentiment="Positive", prob_pos=0.85):
        from src.monitoring.analytics import PredictionAnalyticsStore
        for _ in range(n):
            result = {
                "text": "test", "cleaned_text": "test",
                "sentiment": sentiment, "score": prob_pos,
                "confidence": "High", "mode": "ml_only",
                "sarcasm_detected": False, "sarcasm_probability": 0.0,
                "probabilities": {
                    "Positive": prob_pos,
                    "Neutral": (1 - prob_pos) / 2,
                    "Negative": (1 - prob_pos) / 2,
                }
            }
            self.store.log(result, latency_ms=10.0)

    def test_no_drift_ok_level(self):
        # Use Dirichlet samples so reference and live are both valid simplexes.
        # PSI(identical distribution, identical distribution) must be ~0.
        np.random.seed(42)
        simplex = np.random.dirichlet([5, 2, 3], 200)  # (200, 3) -> pos, neg, neu
        ref_pos = simplex[:, 0].tolist()
        ref_neg = simplex[:, 1].tolist()
        ref_neu = simplex[:, 2].tolist()

        # Build a fresh detector using the first 100 samples as reference
        local_detector = DriftDetector({
            "pos_probs":    ref_pos[:100],
            "neg_probs":    ref_neg[:100],
            "neu_probs":    ref_neu[:100],
            "label_counts": {"Positive": 100},
        })

        # Log the NEXT 100 samples as "live" production data
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        local_store = __import__(
            "src.monitoring.analytics", fromlist=["PredictionAnalyticsStore"]
        ).PredictionAnalyticsStore(db_path=tmp.name)

        for i in range(100, 200):
            result = {
                "text": "test", "cleaned_text": "test",
                "sentiment": "Positive", "score": float(simplex[i, 0]),
                "confidence": "High", "mode": "ml_only",
                "sarcasm_detected": False, "sarcasm_probability": 0.0,
                "probabilities": {
                    "Positive": float(simplex[i, 0]),
                    "Neutral":  float(simplex[i, 2]),
                    "Negative": float(simplex[i, 1]),
                }
            }
            local_store.log(result, latency_ms=10.0)

        report = local_detector.detect(local_store, window_hours=0)
        self.assertIsInstance(report, DriftReport)
        # Same Dirichlet distribution → PSI must be OK or WARNING
        self.assertIn(report.level, ("OK", "WARNING"))

    def test_severe_drift_detected(self):
        # Log data completely opposite to reference (all negative)
        self._log_n(200, "Negative", prob_pos=0.05)
        report = self.detector.detect(self.store, window_hours=0)
        self.assertIn(report.level, ("MODERATE", "SEVERE"))
        self.assertGreater(report.max_psi, PSI_WARNING)

    def test_report_to_dict_structure(self):
        self._log_n(10, "Positive")
        report = self.detector.detect(self.store, window_hours=0)
        d = report.to_dict()
        for key in ("drift_level", "max_psi", "psi_positive", "psi_negative",
                    "psi_neutral", "kl_divergence", "chi2_stat", "chi2_pvalue",
                    "reference_n", "live_n"):
            self.assertIn(key, d)

    def test_from_module(self):
        module = _make_trained_module()
        detector = DriftDetector.from_module(module)
        self.assertGreater(len(detector.ref["pos_probs"]), 0)
        self.assertIn("label_counts", detector.ref)


if __name__ == "__main__":
    unittest.main()
