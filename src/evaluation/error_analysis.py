"""
Error Analysis Engine.

Provides a structured post-hoc analysis of model misclassifications:

  1. Confusion matrix (absolute counts and normalised rates)
  2. Per-class error breakdown (FP, FN, precision, recall, F1)
  3. Hardest examples (highest-confidence wrong predictions)
  4. Error pattern mining (top N-grams that appear more in errors than correct)
  5. Confusion pair heatmap data (which classes get confused most often)
  6. Calibration gap (avg predicted confidence vs actual accuracy per band)

Designed to be called offline (after collecting labelled data) to guide
future model improvements and data collection.
"""
from __future__ import annotations

import re
import math
import collections
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.logger import get_logger

logger = get_logger("ErrorAnalysis")

CLASSES = ["Positive", "Neutral", "Negative"]


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class PredictionRecord:
    """A single labelled prediction for error analysis."""
    text: str
    true_label: str
    pred_label: str
    confidence: float            # max class probability
    probabilities: Dict[str, float] = field(default_factory=dict)

    @property
    def is_correct(self) -> bool:
        return self.true_label == self.pred_label

    @property
    def is_error(self) -> bool:
        return not self.is_correct


@dataclass
class ConfusionMatrix:
    """Confusion matrix with absolute counts and normalised rates."""
    classes: List[str]
    matrix: List[List[int]]          # rows=true, cols=pred

    def normalised(self) -> List[List[float]]:
        """Row-normalise (true-label normalised recall view)."""
        result = []
        for row in self.matrix:
            total = sum(row)
            result.append([round(v / total, 4) if total > 0 else 0.0 for v in row])
        return result

    def to_dict(self) -> dict:
        return {
            "classes":    self.classes,
            "counts":     self.matrix,
            "normalised": self.normalised(),
        }


@dataclass
class ClassErrorSummary:
    label: str
    total_true: int
    total_pred: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    error_rate: float


@dataclass
class HardExample:
    text: str
    true_label: str
    pred_label: str
    confidence: float   # Model was highly confident but wrong


@dataclass
class ErrorPattern:
    """An N-gram that appears more frequently in errors than correct predictions."""
    ngram: str
    error_frequency: float    # Fraction of error examples containing this ngram
    correct_frequency: float  # Fraction of correct examples containing this ngram
    lift: float               # error_frequency / correct_frequency


@dataclass
class CalibrationBand:
    confidence_range: Tuple[float, float]
    sample_count: int
    mean_confidence: float
    actual_accuracy: float
    calibration_gap: float   # mean_confidence - actual_accuracy


@dataclass
class ErrorAnalysisReport:
    total_samples: int
    error_count: int
    error_rate: float
    confusion_matrix: ConfusionMatrix
    class_summaries: Dict[str, ClassErrorSummary]
    hardest_examples: List[HardExample]
    error_patterns: List[ErrorPattern]
    calibration: List[CalibrationBand]
    confusion_pairs: List[Dict]   # Sorted (true, pred) pairs by error count

    def to_dict(self) -> dict:
        return {
            "total_samples":   self.total_samples,
            "error_count":     self.error_count,
            "error_rate":      self.error_rate,
            "confusion_matrix": self.confusion_matrix.to_dict(),
            "class_summaries": {
                k: asdict(v) for k, v in self.class_summaries.items()
            },
            "hardest_examples": [asdict(h) for h in self.hardest_examples],
            "error_patterns":  [asdict(p) for p in self.error_patterns],
            "calibration":     [asdict(b) for b in self.calibration],
            "confusion_pairs": self.confusion_pairs,
        }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b[a-z]+\b", text.lower())


def _extract_ngrams(tokens: List[str], n: int) -> List[str]:
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def _ngram_frequencies(
    records: List[PredictionRecord], n: int = 1
) -> Dict[str, float]:
    """Fraction of records containing each N-gram."""
    counter: Dict[str, int] = collections.defaultdict(int)
    for rec in records:
        ngrams = set(_extract_ngrams(_tokenize(rec.text), n))
        for ng in ngrams:
            counter[ng] += 1
    total = max(len(records), 1)
    return {ng: cnt / total for ng, cnt in counter.items()}


# ── Engine ────────────────────────────────────────────────────────────────────

class ErrorAnalysisEngine:
    """
    Analyse model errors from a list of labelled prediction records.

    Args:
        records:       List of PredictionRecord objects (labelled predictions).
        classes:       Ordered class names (default: Positive, Neutral, Negative).
        top_n_hard:    Number of hardest examples to surface (default: 10).
        top_n_patterns: Number of top error N-gram patterns to return (default: 20).
        n_gram_sizes:  Which N-gram sizes to mine for patterns (default: [1, 2]).
        calibration_bins: Number of confidence bins for calibration (default: 10).
    """

    def __init__(
        self,
        records: List[PredictionRecord],
        classes: Optional[List[str]] = None,
        top_n_hard: int = 10,
        top_n_patterns: int = 20,
        n_gram_sizes: Optional[List[int]] = None,
        calibration_bins: int = 10,
    ):
        if not records:
            raise ValueError("records must be a non-empty list.")
        self.records          = records
        self.classes          = classes or CLASSES
        self.top_n_hard       = top_n_hard
        self.top_n_patterns   = top_n_patterns
        self.n_gram_sizes     = n_gram_sizes or [1, 2]
        self.calibration_bins = calibration_bins

        self._errors   = [r for r in records if r.is_error]
        self._correct  = [r for r in records if r.is_correct]

        logger.info(
            f"ErrorAnalysisEngine: {len(records)} samples, "
            f"{len(self._errors)} errors ({len(self._errors)/len(records)*100:.1f}%)"
        )

    def analyse(self) -> ErrorAnalysisReport:
        """Run the full error analysis pipeline."""
        cm          = self._compute_confusion_matrix()
        summaries   = self._compute_class_summaries(cm)
        hardest     = self._find_hardest_examples()
        patterns    = self._find_error_patterns()
        calibration = self._compute_calibration()
        pairs       = self._compute_confusion_pairs(cm)

        return ErrorAnalysisReport(
            total_samples=len(self.records),
            error_count=len(self._errors),
            error_rate=round(len(self._errors) / len(self.records), 4),
            confusion_matrix=cm,
            class_summaries=summaries,
            hardest_examples=hardest,
            error_patterns=patterns,
            calibration=calibration,
            confusion_pairs=pairs,
        )

    def _compute_confusion_matrix(self) -> ConfusionMatrix:
        idx = {c: i for i, c in enumerate(self.classes)}
        n   = len(self.classes)
        mat = [[0] * n for _ in range(n)]
        for rec in self.records:
            if rec.true_label in idx and rec.pred_label in idx:
                mat[idx[rec.true_label]][idx[rec.pred_label]] += 1
        return ConfusionMatrix(classes=self.classes, matrix=mat)

    def _compute_class_summaries(
        self, cm: ConfusionMatrix
    ) -> Dict[str, ClassErrorSummary]:
        summaries = {}
        idx = {c: i for i, c in enumerate(self.classes)}
        n   = len(self.classes)
        for label in self.classes:
            i    = idx[label]
            tp   = cm.matrix[i][i]
            fp   = sum(cm.matrix[j][i] for j in range(n) if j != i)
            fn   = sum(cm.matrix[i][j] for j in range(n) if j != i)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            total_true = sum(cm.matrix[i])
            total_pred = sum(cm.matrix[j][i] for j in range(n))
            err_rate   = fn / total_true if total_true > 0 else 0.0
            summaries[label] = ClassErrorSummary(
                label=label, total_true=total_true, total_pred=total_pred,
                tp=tp, fp=fp, fn=fn,
                precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4),
                error_rate=round(err_rate, 4),
            )
        return summaries

    def _find_hardest_examples(self) -> List[HardExample]:
        """Return the top-N wrong predictions ordered by model confidence (descending)."""
        sorted_errors = sorted(self._errors, key=lambda r: r.confidence, reverse=True)
        return [
            HardExample(
                text=r.text, true_label=r.true_label,
                pred_label=r.pred_label, confidence=round(r.confidence, 4)
            )
            for r in sorted_errors[: self.top_n_hard]
        ]

    def _find_error_patterns(self) -> List[ErrorPattern]:
        """Mine N-grams that disproportionately appear in error examples."""
        if not self._errors:
            return []

        patterns: List[ErrorPattern] = []
        for n in self.n_gram_sizes:
            err_freq = _ngram_frequencies(self._errors,   n)
            cor_freq = _ngram_frequencies(self._correct,  n) if self._correct else {}
            for ng, e_freq in err_freq.items():
                c_freq = cor_freq.get(ng, 1e-6)
                lift   = e_freq / c_freq
                if lift > 1.2 and e_freq > 0.05:  # At least 5% of errors + 20% lift
                    patterns.append(ErrorPattern(
                        ngram=ng,
                        error_frequency=round(e_freq, 4),
                        correct_frequency=round(c_freq, 4),
                        lift=round(lift, 4),
                    ))

        # Sort by lift descending
        patterns.sort(key=lambda p: p.lift, reverse=True)
        return patterns[: self.top_n_patterns]

    def _compute_calibration(self) -> List[CalibrationBand]:
        """
        Bucket predictions by confidence band and measure actual accuracy per band.
        A well-calibrated model should have mean_confidence ≈ actual_accuracy.
        """
        bins = np.linspace(0.0, 1.0, self.calibration_bins + 1)
        bands: List[CalibrationBand] = []

        for i in range(self.calibration_bins):
            lo, hi = bins[i], bins[i + 1]
            in_band = [r for r in self.records if lo <= r.confidence < hi]
            if not in_band:
                continue
            mean_conf = float(np.mean([r.confidence for r in in_band]))
            accuracy  = sum(1 for r in in_band if r.is_correct) / len(in_band)
            bands.append(CalibrationBand(
                confidence_range=(round(lo, 2), round(hi, 2)),
                sample_count=len(in_band),
                mean_confidence=round(mean_conf, 4),
                actual_accuracy=round(accuracy, 4),
                calibration_gap=round(mean_conf - accuracy, 4),
            ))

        return bands

    def _compute_confusion_pairs(
        self, cm: ConfusionMatrix
    ) -> List[Dict]:
        """Return off-diagonal confusion pairs sorted by count descending."""
        pairs = []
        for i, true_label in enumerate(self.classes):
            for j, pred_label in enumerate(self.classes):
                if i != j and cm.matrix[i][j] > 0:
                    pairs.append({
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "count":      cm.matrix[i][j],
                        "rate":       round(
                            cm.matrix[i][j] / max(sum(cm.matrix[i]), 1), 4
                        ),
                    })
        pairs.sort(key=lambda p: p["count"], reverse=True)
        return pairs
