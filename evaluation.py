"""
evaluation.py - Enhanced evaluation module for a 3-class sentiment classifier.

Provides cross-validation, per-class ROC-AUC, calibration plotting,
inference-latency benchmarking, and a unified full-report entry point.
"""

import time

import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import label_binarize


class Evaluator:
    """Enhanced evaluation suite for a 3-class sentiment model.

    Parameters
    ----------
    model : estimator
        A fitted scikit-learn classifier (may be a ``StackingClassifier``
        whose final estimator is ``LinearSVC``).
    vectorizer : object
        The fitted TF-IDF vectorizer (retained for potential reuse).
    X_train : sparse matrix
        TF-IDF feature matrix for the training set.
    y_train : array-like
        Ground-truth labels for the training set.
    X_test_tfidf : sparse matrix
        TF-IDF feature matrix for the test set.
    y_test : array-like
        Ground-truth labels for the test set.
    target_names : list of str, optional
        Human-readable class names (default ``['Negative', 'Neutral', 'Positive']``).
    """

    def __init__(
        self,
        model,
        vectorizer,
        X_train,
        y_train,
        X_test_tfidf,
        y_test,
        target_names=None,
    ):
        self.model = model
        self.vectorizer = vectorizer
        self.X_train = X_train
        self.y_train = y_train
        self.X_test_tfidf = X_test_tfidf
        self.y_test = y_test
        self.target_names = target_names or ["Negative", "Neutral", "Positive"]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_probability_estimates(self):
        """Obtain probability estimates from the model.

        Tries ``predict_proba`` first; falls back to ``decision_function``
        with softmax normalisation when the final estimator is a
        ``LinearSVC`` (which lacks ``predict_proba``).

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Estimated class probabilities.
        """
        try:
            proba = self.model.predict_proba(self.X_test_tfidf)
        except AttributeError:
            # LinearSVC path - apply numerically-stable softmax
            decision = self.model.decision_function(self.X_test_tfidf)
            decision_shifted = decision - decision.max(axis=1, keepdims=True)
            exp_scores = np.exp(decision_shifted)
            proba = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        return proba

    @staticmethod
    def _section(title: str) -> None:
        """Print a formatted section header."""
        width = 60
        print("\n" + "=" * width)
        print(f"  {title}")
        print("=" * width)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def cross_validate(self, cv=5):
        """Run stratified k-fold cross-validation on the training data.

        Parameters
        ----------
        cv : int, optional
            Number of folds (default 5).

        Returns
        -------
        scores : ndarray
            Per-fold accuracy scores.
        """
        self._section(f"Stratified {cv}-Fold Cross-Validation")

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        scores = cross_val_score(
            self.model, self.X_train, self.y_train, cv=skf, scoring="accuracy"
        )

        print(f"  Fold scores : {np.array2string(scores, precision=4)}")
        print(f"  Mean ± Std  : {scores.mean():.4f} ± {scores.std():.4f}")
        return scores

    def roc_auc_per_class(self):
        """Compute per-class and weighted ROC-AUC (one-vs-rest).

        Returns
        -------
        result : dict
            ``{"per_class": list[float], "weighted": float}``
        """
        self._section("ROC-AUC (One-vs-Rest)")

        proba = self._get_probability_estimates()
        classes = sorted(np.unique(self.y_test))
        y_bin = label_binarize(self.y_test, classes=classes)

        per_class = roc_auc_score(y_bin, proba, multi_class="ovr", average=None)
        weighted = roc_auc_score(y_bin, proba, multi_class="ovr", average="weighted")

        for idx, name in enumerate(self.target_names):
            print(f"  {name:<10s} : {per_class[idx]:.4f}")
        print(f"  {'Weighted':<10s} : {weighted:.4f}")

        return {"per_class": per_class.tolist(), "weighted": float(weighted)}

    def calibration_plot(self, save_path="plot_calibration.png"):
        """Generate and save a calibration reliability diagram.

        Parameters
        ----------
        save_path : str, optional
            File path for the saved figure (default ``'plot_calibration.png'``).
        """
        self._section("Calibration Plot")

        proba = self._get_probability_estimates()
        classes = sorted(np.unique(self.y_test))
        y_bin = label_binarize(self.y_test, classes=classes)

        # Dark-theme colour palette
        bg_color = "#181818"
        axes_color = "#0d1b2a"
        text_color = "#e2e8f0"
        class_colors = ["#ef4444", "#facc15", "#22c55e"]  # red, amber, green

        fig, ax = plt.subplots(figsize=(8, 6))
        fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(axes_color)

        # Perfectly-calibrated reference
        ax.plot(
            [0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.2,
            label="Perfectly calibrated",
        )

        for idx, name in enumerate(self.target_names):
            fraction_pos, mean_pred = calibration_curve(
                y_bin[:, idx], proba[:, idx], n_bins=10, strategy="uniform"
            )
            ax.plot(
                mean_pred,
                fraction_pos,
                marker="o",
                markersize=5,
                linewidth=2,
                color=class_colors[idx],
                label=name,
            )

        ax.set_xlabel("Mean Predicted Probability", color=text_color, fontsize=12)
        ax.set_ylabel("Fraction of Positives", color=text_color, fontsize=12)
        ax.set_title("Calibration Plot (Reliability Diagram)", color=text_color, fontsize=14)
        ax.legend(loc="lower right", facecolor=axes_color, edgecolor="#334155",
                  labelcolor=text_color, fontsize=10)
        ax.tick_params(colors=text_color)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(color="#334155", linestyle="--", linewidth=0.5, alpha=0.6)

        plt.tight_layout()
        fig.savefig(save_path, dpi=150, facecolor=bg_color)
        plt.close(fig)

        print(f"  Calibration plot saved to: {save_path}")

    def inference_latency(self, X_sample_tfidf, n_iterations=1000):
        """Benchmark single-sample inference latency.

        Parameters
        ----------
        X_sample_tfidf : sparse matrix
            Test samples; only the first row is used for prediction.
        n_iterations : int, optional
            Number of timed iterations (default 1000).

        Returns
        -------
        result : dict
            ``{"mean_ms", "std_ms", "min_ms", "max_ms", "meets_target"}``
        """
        self._section("Inference Latency Benchmark")

        single_sample = X_sample_tfidf[:1]
        timings_ms = []

        for _ in range(n_iterations):
            start = time.perf_counter()
            self.model.predict(single_sample)
            end = time.perf_counter()
            timings_ms.append((end - start) * 1000.0)

        timings = np.array(timings_ms)
        mean_ms = float(timings.mean())
        std_ms = float(timings.std())
        min_ms = float(timings.min())
        max_ms = float(timings.max())
        meets_target = mean_ms < 10.0

        print(f"  Iterations : {n_iterations}")
        print(f"  Mean       : {mean_ms:.4f} ms")
        print(f"  Std        : {std_ms:.4f} ms")
        print(f"  Min        : {min_ms:.4f} ms")
        print(f"  Max        : {max_ms:.4f} ms")
        print(f"  Target     : < 10 ms  ->  {'✓ PASS' if meets_target else '✗ FAIL'}")

        return {
            "mean_ms": mean_ms,
            "std_ms": std_ms,
            "min_ms": min_ms,
            "max_ms": max_ms,
            "meets_target": meets_target,
        }

    def full_report(self, save_calibration="plot_calibration.png"):
        """Run every evaluation step and print a consolidated summary.

        Parameters
        ----------
        save_calibration : str, optional
            File path for the calibration plot (default ``'plot_calibration.png'``).
        """
        banner = "FULL EVALUATION REPORT"
        print("\n" + "+" + "=" * 60 + "+")
        print(f"|{banner:^60s}|")
        print("+" + "=" * 60 + "+")

        cv_scores = self.cross_validate()
        roc_results = self.roc_auc_per_class()
        self.calibration_plot(save_path=save_calibration)
        latency_results = self.inference_latency(self.X_test_tfidf)

        self._section("Summary")
        print(f"  CV Accuracy       : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"  ROC-AUC (weighted): {roc_results['weighted']:.4f}")
        print(f"  Latency (mean)    : {latency_results['mean_ms']:.4f} ms")
        print(f"  Meets <10 ms      : {'Yes' if latency_results['meets_target'] else 'No'}")
        print("=" * 60 + "\n")
