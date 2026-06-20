"""
Data Drift Detector.

Detects distributional shift in incoming prediction data by comparing
a reference window (training-time distribution) against a live window
(recent production predictions) using:

  1. Population Stability Index (PSI) on sentiment class probabilities
  2. Chi-squared test on the sentiment label distribution
  3. KL divergence on the class probability distributions

Alerts are raised when PSI > 0.2 (moderate drift) or > 0.25 (severe drift),
following industry conventions from credit scoring literature.

Reference:
  Siddiqi, N. (2006). Credit Risk Scorecards. Wiley.
"""
import math
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.logger import get_logger

logger = get_logger("DriftDetector")

# PSI thresholds
PSI_WARNING  = 0.10   # slight drift
PSI_MODERATE = 0.20   # significant drift
PSI_SEVERE   = 0.25   # severe drift


def _safe_log(x: float) -> float:
    return math.log(x) if x > 0 else 0.0


# ── PSI ───────────────────────────────────────────────────────────────────────

def compute_psi(expected: np.ndarray, actual: np.ndarray,
                n_bins: int = 10, eps: float = 1e-6) -> float:
    """
    Compute the Population Stability Index between two 1-D score arrays.

    Args:
        expected: Reference distribution scores (e.g., training pos-probs).
        actual:   Current distribution scores (e.g., recent pos-probs).
        n_bins:   Number of equal-width bins (default 10).
        eps:      Small constant to avoid log(0).

    Returns:
        PSI value. Interpretation:
          < 0.10  → no significant change
          0.10–0.20 → moderate change (monitor)
          > 0.20  → significant change (investigate)
    """
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bins[0] = -np.inf
    bins[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=bins)
    act_counts, _ = np.histogram(actual,   bins=bins)

    exp_pct = (exp_counts / len(expected)).clip(eps)
    act_pct = (act_counts / len(actual)).clip(eps)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 6)


# ── KL Divergence ─────────────────────────────────────────────────────────────

def compute_kl_divergence(p: Dict[str, float], q: Dict[str, float],
                          eps: float = 1e-9) -> float:
    """
    KL(P || Q) on two discrete distributions given as label->probability dicts.
    Labels missing from either dict get probability eps.
    """
    labels = set(p) | set(q)
    kl = 0.0
    for label in labels:
        pi = p.get(label, eps)
        qi = q.get(label, eps)
        kl += pi * _safe_log(pi / qi)
    return round(kl, 6)


# ── Chi-Squared ───────────────────────────────────────────────────────────────

def compute_chi_squared(
    reference_counts: Dict[str, int], live_counts: Dict[str, int]
) -> Tuple[float, float]:
    """
    Chi-squared goodness-of-fit test comparing live label counts to reference.

    Returns: (chi2_stat, p_value)
    """
    from scipy.stats import chisquare

    labels = sorted(set(reference_counts) | set(live_counts))
    ref = np.array([reference_counts.get(l, 0) for l in labels], dtype=float)
    live = np.array([live_counts.get(l, 0) for l in labels], dtype=float)

    if ref.sum() == 0 or live.sum() == 0:
        return 0.0, 1.0

    # Normalise reference to same total as live for chi2
    ref_scaled = ref / ref.sum() * live.sum()
    stat, pval = chisquare(live, f_exp=ref_scaled)
    return round(float(stat), 4), round(float(pval), 6)


# ── Drift Report ──────────────────────────────────────────────────────────────

class DriftReport:
    """Container for all drift metrics computed in a single detection run."""

    def __init__(
        self,
        psi_pos: float,
        psi_neg: float,
        psi_neu: float,
        kl_divergence: float,
        chi2_stat: float,
        chi2_pval: float,
        reference_n: int,
        live_n: int,
    ):
        self.psi_pos      = psi_pos
        self.psi_neg      = psi_neg
        self.psi_neu      = psi_neu
        self.kl_divergence = kl_divergence
        self.chi2_stat    = chi2_stat
        self.chi2_pval    = chi2_pval
        self.reference_n  = reference_n
        self.live_n       = live_n

        # Aggregate PSI as max across classes
        self.max_psi = max(psi_pos, psi_neg, psi_neu)

        if self.max_psi >= PSI_SEVERE:
            self.level = "SEVERE"
        elif self.max_psi >= PSI_MODERATE:
            self.level = "MODERATE"
        elif self.max_psi >= PSI_WARNING:
            self.level = "WARNING"
        else:
            self.level = "OK"

    def to_dict(self) -> dict:
        return {
            "drift_level":    self.level,
            "max_psi":        self.max_psi,
            "psi_positive":   self.psi_pos,
            "psi_negative":   self.psi_neg,
            "psi_neutral":    self.psi_neu,
            "kl_divergence":  self.kl_divergence,
            "chi2_stat":      self.chi2_stat,
            "chi2_pvalue":    self.chi2_pval,
            "reference_n":    self.reference_n,
            "live_n":         self.live_n,
        }


# ── Drift Detector ────────────────────────────────────────────────────────────

class DriftDetector:
    """
    Computes drift between a reference distribution and live analytics data.

    Usage:
        detector = DriftDetector(reference_distribution)
        report   = detector.detect(analytics_store, window_hours=24)
        if report.level in ("MODERATE", "SEVERE"):
            trigger_retraining()
    """

    def __init__(self, reference_distribution: Dict[str, Dict]):
        """
        Args:
            reference_distribution: Dict with keys:
              "pos_probs": list[float]  — positive-class probs from training
              "neg_probs": list[float]  — negative-class probs from training
              "neu_probs": list[float]  — neutral-class probs from training
              "label_counts": dict[str, int]  — {"Positive": N, ...}
        """
        self.ref = reference_distribution
        logger.info(
            f"DriftDetector initialised with reference_n="
            f"{len(self.ref.get('pos_probs', []))} samples."
        )

    def detect(self, analytics_store, window_hours: float = 24.0) -> DriftReport:
        """
        Compare live window against the reference distribution.

        Args:
            analytics_store: PredictionAnalyticsStore instance.
            window_hours:    How many hours of live data to compare against.

        Returns:
            DriftReport with PSI, KL divergence, chi-squared metrics.
        """
        import time
        since = time.time() - window_hours * 3600 if window_hours > 0 else None

        # Pull live class-probability arrays from the analytics DB
        live_pos, live_neg, live_neu, live_counts = self._fetch_live_data(
            analytics_store, since
        )

        ref_pos = np.array(self.ref.get("pos_probs", []))
        ref_neg = np.array(self.ref.get("neg_probs", []))
        ref_neu = np.array(self.ref.get("neu_probs", []))
        ref_counts = self.ref.get("label_counts", {})

        psi_pos = compute_psi(ref_pos, live_pos)
        psi_neg = compute_psi(ref_neg, live_neg)
        psi_neu = compute_psi(ref_neu, live_neu)

        # KL divergence on normalised label distributions
        ref_total  = max(sum(ref_counts.values()), 1)
        live_total = max(sum(live_counts.values()), 1)
        ref_dist  = {k: v / ref_total  for k, v in ref_counts.items()}
        live_dist = {k: v / live_total for k, v in live_counts.items()}
        kl = compute_kl_divergence(live_dist, ref_dist)

        chi2_stat, chi2_pval = compute_chi_squared(ref_counts, live_counts)

        report = DriftReport(
            psi_pos=psi_pos, psi_neg=psi_neg, psi_neu=psi_neu,
            kl_divergence=kl,
            chi2_stat=chi2_stat, chi2_pval=chi2_pval,
            reference_n=len(ref_pos),
            live_n=len(live_pos),
        )

        logger.info(
            f"Drift detection complete: level={report.level}, "
            f"max_psi={report.max_psi}, kl={kl}, chi2_pval={chi2_pval}"
        )
        return report

    @staticmethod
    def _fetch_live_data(store, since_epoch):
        """Pull raw probability columns from the analytics SQLite DB."""
        where, params = store._build_filter(since_epoch, None)
        with store._conn() as conn:
            rows = conn.execute(
                f"SELECT prob_pos, prob_neg, prob_neu, sentiment "
                f"FROM predictions {where}",
                params,
            ).fetchall()

        pos  = np.array([r["prob_pos"] for r in rows])
        neg  = np.array([r["prob_neg"] for r in rows])
        neu  = np.array([r["prob_neu"] for r in rows])
        cnts: Dict[str, int] = {}
        for r in rows:
            cnts[r["sentiment"]] = cnts.get(r["sentiment"], 0) + 1

        return pos, neg, neu, cnts

    @classmethod
    def from_module(cls, module) -> "DriftDetector":
        """
        Build a DriftDetector by extracting the training-set distribution
        from a fully trained SentimentModule instance.

        This snapshots the reference distribution at training time so drift
        is measured against the actual training data, not a hardcoded prior.
        """
        if module.model is None or module.X_test_tfidf is None:
            raise RuntimeError("Module must be fully trained before building DriftDetector.")

        proba = module.model.predict_proba(module.X_test_tfidf)  # (N, 3)
        labels = ["Negative", "Neutral", "Positive"]
        label_arr = [labels[p] for p in module.y_test]
        label_counts = {}
        for l in label_arr:
            label_counts[l] = label_counts.get(l, 0) + 1

        return cls({
            "neg_probs":    proba[:, 0].tolist(),
            "neu_probs":    proba[:, 1].tolist(),
            "pos_probs":    proba[:, 2].tolist(),
            "label_counts": label_counts,
        })
