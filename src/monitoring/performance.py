"""
Model Performance Monitor.

Computes classification metrics (accuracy, precision, recall, F1)
over rolling windows of ground-truth-labelled predictions stored in
the analytics database.

In production, ground-truth labels arrive via a feedback loop
(e.g., human annotations or downstream task outcomes). This module
provides:

  1. PerformanceMonitor  — rolling metric computation from the analytics DB
  2. /monitoring/performance  — FastAPI endpoint (wired in app.py)
  3. LabelFeedbackStore  — lightweight SQLite store for ground-truth labels
  4. /monitoring/label   — endpoint to submit ground-truth labels for logged
                           predictions (enables closed-loop evaluation)

Without ground-truth labels the monitor returns population-level
confidence and distribution statistics, which are always available.
"""
import sqlite3
import threading
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from contextlib import contextmanager

import numpy as np

from src.utils.logger import get_logger

logger = get_logger("PerfMonitor")

LABELS_DB_PATH = Path("logs/labels.db")

# ── Label Feedback Store ─────────────────────────────────────────────────────

class LabelFeedbackStore:
    """
    Stores ground-truth labels submitted for previously logged predictions.

    Each label links a (timestamp, text hash) pair to a ground-truth
    sentiment class so performance metrics can be computed retrospectively.
    """

    CREATE_SQL = """
    CREATE TABLE IF NOT EXISTS labels (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        submitted_at  TEXT    NOT NULL,
        text_hash     TEXT    NOT NULL UNIQUE,
        predicted     TEXT    NOT NULL,
        ground_truth  TEXT    NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_text_hash ON labels(text_hash);
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path or LABELS_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()
        logger.info(f"LabelFeedbackStore ready at {self.db_path}")

    @contextmanager
    def _conn(self):
        with self._lock:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _init_db(self):
        with self._conn() as conn:
            for stmt in self.CREATE_SQL.strip().split(";"):
                s = stmt.strip()
                if s:
                    conn.execute(s)

    def submit(self, text_hash: str, predicted: str, ground_truth: str) -> bool:
        """
        Submit a ground-truth label for a previously seen prediction.

        Args:
            text_hash:    SHA256 hex digest of the original text.
            predicted:    The model's predicted class.
            ground_truth: The correct class.

        Returns:
            True if inserted (new), False if text_hash already labelled.
        """
        try:
            with self._conn() as conn:
                conn.execute(
                    "INSERT INTO labels (submitted_at, text_hash, predicted, ground_truth) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00', 'Z'),
                        text_hash,
                        predicted,
                        ground_truth,
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False  # Duplicate

    def fetch_all(self) -> List[Dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT text_hash, predicted, ground_truth FROM labels"
            ).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM labels").fetchone()[0]


# ── Metric Helpers ─────────────────────────────────────────────────────────────

def _precision_recall_f1(
    y_true: List[str], y_pred: List[str], labels: List[str]
) -> Dict[str, Dict[str, float]]:
    """Per-class precision, recall, F1 (macro + weighted averages)."""
    result: Dict[str, Dict] = {}
    tp_sum = fp_sum = fn_sum = 0
    weights = []

    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = tp + fn

        prec   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1     = (2 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0

        result[label] = {
            "precision": round(prec, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
            "support":   support,
        }
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
        weights.append(support)

    n = len(y_true)
    micro_p = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    micro_r = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    macro_p = float(np.mean([result[l]["precision"] for l in labels]))
    macro_r = float(np.mean([result[l]["recall"]    for l in labels]))
    macro_f1 = float(np.mean([result[l]["f1"]       for l in labels]))

    total_support = sum(weights)
    if total_support > 0:
        weighted_f1 = float(sum(result[l]["f1"] * result[l]["support"] for l in labels) / total_support)
    else:
        weighted_f1 = 0.0

    result["macro_avg"] = {
        "precision": round(macro_p, 4),
        "recall":    round(macro_r, 4),
        "f1":        round(macro_f1, 4),
        "support":   n,
    }
    result["weighted_avg"] = {
        "precision": round(
            sum(result[l]["precision"] * result[l]["support"] for l in labels) / total_support
            if total_support else 0.0, 4),
        "recall":    round(
            sum(result[l]["recall"] * result[l]["support"] for l in labels) / total_support
            if total_support else 0.0, 4),
        "f1":        round(weighted_f1, 4),
        "support":   n,
    }
    result["micro_avg"] = {
        "precision": round(micro_p, 4),
        "recall":    round(micro_r, 4),
        "f1":        round(micro_f1, 4),
        "support":   n,
    }
    return result


# ── Performance Monitor ─────────────────────────────────────────────────────

class PerformanceMonitor:
    """
    Computes model performance metrics over rolling windows.

    When ground-truth labels are available (via LabelFeedbackStore),
    classification metrics are computed. Without labels, population
    statistics from the analytics store are returned instead.
    """

    CLASSES = ["Positive", "Neutral", "Negative"]

    def __init__(
        self,
        analytics_store,
        label_store: Optional[LabelFeedbackStore] = None,
    ):
        self.analytics = analytics_store
        self.labels    = label_store

    def summary(self, window_hours: float = 24.0) -> Dict:
        """
        Return a full performance summary for the given look-back window.

        If labelled data is available, includes classification metrics.
        Always includes population statistics (distribution, confidence,
        latency, volume).
        """
        import time
        since = time.time() - window_hours * 3600 if window_hours > 0 else None

        out: Dict = {
            "window_hours":           window_hours,
            "total_predictions":      self.analytics.total_predictions(since),
            "sentiment_distribution": self.analytics.sentiment_distribution(since),
            "confidence_distribution": self.analytics.confidence_distribution(since),
            "latency_percentiles_ms": self.analytics.latency_percentiles(since),
            "sarcasm_rate":           self.analytics.sarcasm_rate(since),
            "has_ground_truth":       False,
            "classification_metrics": None,
            "accuracy":               None,
        }

        if self.labels and self.labels.count() > 0:
            rows = self.labels.fetch_all()
            y_true = [r["ground_truth"] for r in rows]
            y_pred = [r["predicted"]    for r in rows]
            n      = len(y_true)
            accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / n if n else 0.0
            metrics = _precision_recall_f1(y_true, y_pred, self.CLASSES)

            out["has_ground_truth"]       = True
            out["labelled_sample_count"]  = n
            out["accuracy"]               = round(accuracy, 4)
            out["classification_metrics"] = metrics

        return out

    def mean_confidence_score(self, window_hours: float = 24.0) -> float:
        """
        Average predicted max-class probability over the look-back window.
        This is a model-level calibration proxy even without ground truth.
        """
        import time
        since = time.time() - window_hours * 3600 if window_hours > 0 else None
        where, params = self.analytics._build_filter(since, None)
        with self.analytics._conn() as conn:
            rows = conn.execute(
                f"SELECT MAX(prob_pos, prob_neg, prob_neu) as max_p "
                f"FROM predictions {where}",
                params,
            ).fetchall()
        vals = [r["max_p"] for r in rows if r["max_p"] is not None]
        return round(float(np.mean(vals)), 4) if vals else 0.0


# ── Singletons ────────────────────────────────────────────────────────────────

_label_store: Optional[LabelFeedbackStore] = None
_label_lock = threading.Lock()


def get_label_store() -> LabelFeedbackStore:
    global _label_store
    if _label_store is None:
        with _label_lock:
            if _label_store is None:
                _label_store = LabelFeedbackStore()
    return _label_store


def get_performance_monitor(analytics_store) -> PerformanceMonitor:
    return PerformanceMonitor(analytics_store, get_label_store())
