"""
Tests for the error analysis engine (Commit 24).
"""
import unittest
from src.evaluation.error_analysis import (
    PredictionRecord, ErrorAnalysisEngine, ConfusionMatrix,
    CalibrationBand, HardExample, ErrorPattern, CLASSES,
)


def _rec(text, true_label, pred_label, confidence=0.9):
    return PredictionRecord(
        text=text,
        true_label=true_label,
        pred_label=pred_label,
        confidence=confidence,
        probabilities={"Positive": confidence, "Neutral": 0.05, "Negative": 0.05},
    )


def _make_perfect_records(n=30):
    labels = CLASSES * (n // len(CLASSES) + 1)
    return [_rec(f"text {i}", labels[i], labels[i], confidence=0.9) for i in range(n)]


def _make_mixed_records():
    """Create records with a controlled mix of correct/incorrect predictions."""
    return [
        # Correct
        _rec("great product love it", "Positive", "Positive", 0.92),
        _rec("awesome experience", "Positive", "Positive", 0.88),
        _rec("terrible service", "Negative", "Negative", 0.95),
        _rec("not good at all", "Negative", "Negative", 0.85),
        _rec("it is okay nothing special", "Neutral", "Neutral", 0.70),
        # Errors - confident wrong
        _rec("great but not awful", "Positive", "Negative", 0.91),   # FN for Positive
        _rec("not terrible I suppose", "Neutral", "Negative", 0.87), # FN for Neutral
        _rec("nothing special love", "Negative", "Positive", 0.83),  # FN for Negative
    ]


class TestPredictionRecord(unittest.TestCase):

    def test_is_correct(self):
        r = _rec("text", "Positive", "Positive")
        self.assertTrue(r.is_correct)
        self.assertFalse(r.is_error)

    def test_is_error(self):
        r = _rec("text", "Positive", "Negative")
        self.assertTrue(r.is_error)
        self.assertFalse(r.is_correct)


class TestConfusionMatrix(unittest.TestCase):

    def test_perfect_diagonal(self):
        records = _make_perfect_records(30)
        engine = ErrorAnalysisEngine(records)
        cm = engine._compute_confusion_matrix()
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if i == j:
                    self.assertGreater(cm.matrix[i][j], 0)
                else:
                    self.assertEqual(cm.matrix[i][j], 0)

    def test_normalised_rows_sum_to_one(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records)
        cm = engine._compute_confusion_matrix()
        normalised = cm.normalised()
        for row in normalised:
            if sum(row) > 0:
                self.assertAlmostEqual(sum(row), 1.0, places=3)

    def test_to_dict_structure(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records)
        cm = engine._compute_confusion_matrix()
        d = cm.to_dict()
        self.assertIn("classes", d)
        self.assertIn("counts", d)
        self.assertIn("normalised", d)


class TestClassSummaries(unittest.TestCase):

    def test_perfect_summaries_all_ones(self):
        records = _make_perfect_records(30)
        engine = ErrorAnalysisEngine(records)
        cm = engine._compute_confusion_matrix()
        summaries = engine._compute_class_summaries(cm)
        for label in CLASSES:
            s = summaries[label]
            self.assertAlmostEqual(s.precision, 1.0)
            self.assertAlmostEqual(s.recall, 1.0)
            self.assertAlmostEqual(s.f1, 1.0)
            self.assertEqual(s.error_rate, 0.0)

    def test_error_summaries_have_nonzero_fp_fn(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records)
        cm = engine._compute_confusion_matrix()
        summaries = engine._compute_class_summaries(cm)
        # There are errors so at least one class must have FP or FN > 0
        has_error = any(
            summaries[l].fp > 0 or summaries[l].fn > 0 for l in CLASSES
        )
        self.assertTrue(has_error)


class TestHardestExamples(unittest.TestCase):

    def test_returns_only_errors(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records, top_n_hard=5)
        hardest = engine._find_hardest_examples()
        for ex in hardest:
            self.assertNotEqual(ex.true_label, ex.pred_label)

    def test_sorted_by_confidence_descending(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records, top_n_hard=10)
        hardest = engine._find_hardest_examples()
        for i in range(len(hardest) - 1):
            self.assertGreaterEqual(hardest[i].confidence, hardest[i+1].confidence)

    def test_respects_top_n_limit(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records, top_n_hard=2)
        hardest = engine._find_hardest_examples()
        self.assertLessEqual(len(hardest), 2)


class TestErrorPatterns(unittest.TestCase):

    def test_patterns_have_positive_lift(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records, top_n_patterns=20)
        patterns = engine._find_error_patterns()
        for p in patterns:
            self.assertGreater(p.lift, 0)

    def test_sorted_by_lift_descending(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records)
        patterns = engine._find_error_patterns()
        for i in range(len(patterns) - 1):
            self.assertGreaterEqual(patterns[i].lift, patterns[i+1].lift)

    def test_no_errors_returns_empty(self):
        records = _make_perfect_records(15)
        engine = ErrorAnalysisEngine(records)
        patterns = engine._find_error_patterns()
        self.assertEqual(patterns, [])


class TestCalibration(unittest.TestCase):

    def test_bands_have_correct_fields(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records, calibration_bins=5)
        bands = engine._compute_calibration()
        for band in bands:
            self.assertIsInstance(band, CalibrationBand)
            self.assertGreater(band.sample_count, 0)
            self.assertGreaterEqual(band.actual_accuracy, 0.0)
            self.assertLessEqual(band.actual_accuracy, 1.0)

    def test_perfect_classifier_zero_gap(self):
        records = _make_perfect_records(30)
        # Force uniform high confidence so all land in one bin
        for r in records:
            r.confidence = 0.9
        engine = ErrorAnalysisEngine(records, calibration_bins=5)
        bands = engine._compute_calibration()
        high_conf_bands = [b for b in bands if b.confidence_range[0] >= 0.8]
        for band in high_conf_bands:
            self.assertAlmostEqual(band.actual_accuracy, 1.0, places=1)


class TestFullAnalysis(unittest.TestCase):

    def test_analyse_returns_report(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records)
        report = engine.analyse()
        self.assertEqual(report.total_samples, len(records))
        self.assertEqual(report.error_count, 3)
        self.assertAlmostEqual(report.error_rate, 3/8, places=3)

    def test_to_dict_all_keys_present(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records)
        report = engine.analyse()
        d = report.to_dict()
        for key in ("total_samples", "error_count", "error_rate",
                    "confusion_matrix", "class_summaries",
                    "hardest_examples", "error_patterns",
                    "calibration", "confusion_pairs"):
            self.assertIn(key, d)

    def test_confusion_pairs_sorted_by_count(self):
        records = _make_mixed_records()
        engine = ErrorAnalysisEngine(records)
        report = engine.analyse()
        pairs = report.confusion_pairs
        if len(pairs) > 1:
            for i in range(len(pairs) - 1):
                self.assertGreaterEqual(pairs[i]["count"], pairs[i+1]["count"])

    def test_empty_records_raises(self):
        with self.assertRaises(ValueError):
            ErrorAnalysisEngine([])


if __name__ == "__main__":
    unittest.main()
