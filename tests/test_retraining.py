"""
Tests for the automatic retraining pipeline (Commit 23).
"""
import tempfile
import time
import threading
import unittest
from unittest.mock import MagicMock, patch, call

from src.monitoring.retraining import (
    RetrainingLog, RetrainingScheduler, run_retraining,
    DRIFT_LEVEL_ORDER,
)
from src.monitoring.drift import DriftReport


def _make_report(level="SEVERE", psi=0.5):
    return DriftReport(
        psi_pos=psi, psi_neg=psi, psi_neu=psi,
        kl_divergence=0.3, chi2_stat=10.0, chi2_pval=0.001,
        reference_n=200, live_n=100,
    )


def _make_registry():
    registry = MagicMock()
    registry.save.return_value = "/models/v99/pipeline.joblib"
    return registry


def _make_analytics():
    return MagicMock()


def _make_detector(level="SEVERE"):
    detector = MagicMock()
    detector.detect.return_value = _make_report(level=level)
    return detector


def _make_factory():
    """Factory that returns a mock trained SentimentModule."""
    module = MagicMock()
    module.preprocess.return_value = None
    module.vectorize.return_value = None
    module.build_model.return_value = None
    module.train.return_value = None
    return lambda: module


# ── RetrainingLog ─────────────────────────────────────────────────────────────

class TestRetrainingLog(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.log = RetrainingLog(db_path=tmp.name)

    def test_record_and_count(self):
        self.log.record("drift_threshold_exceeded", "SEVERE", 0.8, "success",
                        model_path="/models/v1.joblib", duration_s=120.0)
        self.assertEqual(self.log.count(), 1)

    def test_record_failure(self):
        self.log.record("drift_threshold_exceeded", "MODERATE", 0.21, "failed",
                        error_msg="Out of memory")
        rows = self.log.recent(1)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertEqual(rows[0]["error_msg"], "Out of memory")

    def test_recent_order(self):
        for i in range(5):
            self.log.record("manual", "WARNING", 0.1 + i * 0.05, "success")
        rows = self.log.recent(3)
        self.assertEqual(len(rows), 3)
        # Most recent first
        self.assertGreater(rows[0]["id"], rows[1]["id"])

    def test_empty_log(self):
        self.assertEqual(self.log.count(), 0)
        self.assertEqual(self.log.recent(), [])


# ── run_retraining ────────────────────────────────────────────────────────────

class TestRunRetraining(unittest.TestCase):

    def test_successful_retraining(self):
        registry = _make_registry()
        factory  = _make_factory()
        report   = _make_report("SEVERE", psi=0.5)
        result   = run_retraining(factory, registry, report)
        self.assertEqual(result["status"], "success")
        self.assertIsNotNone(result["model_path"])
        self.assertGreaterEqual(result["duration_s"], 0)  # mocked training is instant
        registry.save.assert_called_once()

    def test_failed_retraining(self):
        registry = _make_registry()
        registry.save.side_effect = RuntimeError("Disk full")
        factory  = _make_factory()
        report   = _make_report("SEVERE")
        result   = run_retraining(factory, registry, report)
        self.assertEqual(result["status"], "failed")
        self.assertIn("Disk full", result["error"])
        self.assertIsNone(result["model_path"])


# ── RetrainingScheduler ───────────────────────────────────────────────────────

class TestRetrainingScheduler(unittest.TestCase):

    def _make_scheduler(self, level="SEVERE", trigger="MODERATE",
                        cooldown=0, live_n=100, log=None):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        report = _make_report(level=level)
        report_copy = DriftReport(
            psi_pos=0.5, psi_neg=0.5, psi_neu=0.5,
            kl_divergence=0.3, chi2_stat=10.0, chi2_pval=0.001,
            reference_n=200, live_n=live_n,
        )
        detector = MagicMock()
        detector.detect.return_value = report_copy

        return RetrainingScheduler(
            analytics_store=_make_analytics(),
            drift_detector=detector,
            model_registry=_make_registry(),
            module_factory=_make_factory(),
            trigger_level=trigger,
            check_interval_s=9999,
            cooldown_s=cooldown,
            retrain_log=RetrainingLog(db_path=tmp.name),
        )

    def test_drift_below_threshold_skipped(self):
        # Build a report with PSI=0 so DriftReport.level is "OK"
        ok_report = DriftReport(
            psi_pos=0.0, psi_neg=0.0, psi_neu=0.0,
            kl_divergence=0.0, chi2_stat=0.0, chi2_pval=1.0,
            reference_n=200, live_n=100,
        )
        detector = MagicMock()
        detector.detect.return_value = ok_report
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        sched = RetrainingScheduler(
            analytics_store=_make_analytics(),
            drift_detector=detector,
            model_registry=_make_registry(),
            module_factory=_make_factory(),
            trigger_level="MODERATE",
            cooldown_s=0,
            retrain_log=RetrainingLog(db_path=tmp.name),
        )
        outcome = sched.check_and_maybe_retrain()
        self.assertFalse(outcome["retrained"])
        self.assertIsNotNone(outcome["skipped_reason"])

    def test_drift_above_threshold_triggers(self):
        sched = self._make_scheduler(level="SEVERE", trigger="MODERATE", cooldown=0, live_n=100)
        outcome = sched.check_and_maybe_retrain()
        self.assertTrue(outcome["retrained"])
        self.assertEqual(outcome["retrain_result"]["status"], "success")

    def test_cooldown_prevents_second_run(self):
        sched = self._make_scheduler(level="SEVERE", trigger="MODERATE",
                                     cooldown=9999, live_n=100)
        outcome1 = sched.check_and_maybe_retrain()
        outcome2 = sched.check_and_maybe_retrain()
        self.assertTrue(outcome1["retrained"])
        self.assertFalse(outcome2["retrained"])
        self.assertIn("cooldown", outcome2["skipped_reason"])

    def test_insufficient_data_skipped(self):
        sched = self._make_scheduler(level="SEVERE", trigger="MODERATE",
                                     cooldown=0, live_n=10)
        outcome = sched.check_and_maybe_retrain()
        self.assertFalse(outcome["retrained"])
        self.assertIn("insufficient", outcome["skipped_reason"])

    def test_on_success_callback_called(self):
        callback = MagicMock()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        report = DriftReport(
            psi_pos=0.5, psi_neg=0.5, psi_neu=0.5,
            kl_divergence=0.3, chi2_stat=10.0, chi2_pval=0.001,
            reference_n=200, live_n=100,
        )
        detector = MagicMock()
        detector.detect.return_value = report

        sched = RetrainingScheduler(
            analytics_store=_make_analytics(),
            drift_detector=detector,
            model_registry=_make_registry(),
            module_factory=_make_factory(),
            trigger_level="MODERATE",
            cooldown_s=0,
            retrain_log=RetrainingLog(db_path=tmp.name),
            on_retrain_success=callback,
        )
        sched.check_and_maybe_retrain()
        callback.assert_called_once()

    def test_retraining_logged(self):
        sched = self._make_scheduler(level="SEVERE", trigger="MODERATE",
                                     cooldown=0, live_n=100)
        sched.check_and_maybe_retrain()
        self.assertEqual(sched.log.count(), 1)
        entry = sched.log.recent(1)[0]
        self.assertEqual(entry["drift_level"], "SEVERE")
        self.assertEqual(entry["status"], "success")

    def test_invalid_trigger_level_raises(self):
        with self.assertRaises(ValueError):
            RetrainingScheduler(
                analytics_store=_make_analytics(),
                drift_detector=_make_detector(),
                model_registry=_make_registry(),
                module_factory=_make_factory(),
                trigger_level="INVALID",
            )

    def test_start_stop_thread(self):
        sched = self._make_scheduler(level="OK", trigger="MODERATE")
        sched.start()
        self.assertTrue(sched.is_running())
        sched.stop(timeout=2.0)
        self.assertFalse(sched.is_running())

    def test_drift_level_order(self):
        # Ensure level ordering is monotonically increasing
        self.assertLess(DRIFT_LEVEL_ORDER["OK"],       DRIFT_LEVEL_ORDER["WARNING"])
        self.assertLess(DRIFT_LEVEL_ORDER["WARNING"],  DRIFT_LEVEL_ORDER["MODERATE"])
        self.assertLess(DRIFT_LEVEL_ORDER["MODERATE"], DRIFT_LEVEL_ORDER["SEVERE"])


if __name__ == "__main__":
    unittest.main()
