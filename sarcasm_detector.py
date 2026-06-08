"""
Sarcasm Detection Module
========================

Provides a SarcasmDetector class that trains a Logistic Regression classifier
on TF-IDF features extracted from the iSarcasm dataset (HuggingFace) to detect
sarcasm in text.

Usage:
    >>> detector = SarcasmDetector()
    >>> detector.train()
    >>> result = detector.detect("Oh great, another Monday.")
    >>> print(result)
    {'sarcasm_detected': True, 'sarcasm_probability': 0.73}
"""

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


class SarcasmDetector:
    """Detects sarcasm in text using a TF-IDF + Logistic Regression pipeline.

    The detector is trained on the iSarcasm dataset from HuggingFace
    (``jonathanlinml/isarcasm``), which contains tweets labelled as sarcastic
    (1) or not sarcastic (0).

    Attributes:
        vectorizer (TfidfVectorizer | None): Fitted TF-IDF vectorizer.
        classifier (LogisticRegression | None): Fitted logistic regression model.
        threshold (float): Probability threshold for sarcasm classification.

    Example:
        >>> detector = SarcasmDetector()
        >>> detector.train()
        >>> detector.detect("Wow I just love waiting in traffic")
        {'sarcasm_detected': True, 'sarcasm_probability': 0.82}
    """

    def __init__(self, threshold: float = 0.5) -> None:
        """Initialise the SarcasmDetector.

        Args:
            threshold: Probability threshold above which text is classified as
                sarcastic. Defaults to 0.5.
        """
        self.vectorizer: TfidfVectorizer | None = None
        self.classifier: LogisticRegression | None = None
        self.threshold: float = threshold
        self._is_trained: bool = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_trained(self) -> bool:
        """bool: Whether the model has been successfully trained."""
        return self._is_trained

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Download the iSarcasm dataset, train the classifier, and print accuracy.

        The method combines the train and test splits of
        ``jonathanlinml/isarcasm``, extracts TF-IDF features (unigrams +
        bigrams, max 10 000 features), and fits a Logistic Regression model.

        A classification report (precision / recall / F1) on a held-out
        20 % test split is printed to stdout.

        If the dataset cannot be downloaded (e.g. no internet connection), a
        warning is printed and :pyattr:`is_trained` remains ``False``.
        """
        # ---- Load dataset ------------------------------------------------
        try:
            from datasets import load_dataset  # type: ignore[import-untyped]

            dataset = load_dataset("jonathanlinml/isarcasm")
        except Exception as exc:
            print(
                f"[SarcasmDetector] WARNING: Could not download the iSarcasm "
                f"dataset. Training aborted.\n  Reason: {exc}"
            )
            self._is_trained = False
            return

        # ---- Combine splits ----------------------------------------------
        texts: list[str] = []
        labels: list[int] = []

        for split_name in dataset:
            split = dataset[split_name]
            texts.extend(split["tweet"])
            labels.extend(split["label"])

        print(
            f"[SarcasmDetector] Loaded {len(texts)} samples from "
            f"{list(dataset.keys())} splits."
        )

        # ---- Train / test split ------------------------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )

        # ---- TF-IDF vectorisation ----------------------------------------
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10_000,
            sublinear_tf=True,
        )
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)

        # ---- Logistic Regression -----------------------------------------
        self.classifier = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        )
        self.classifier.fit(X_train_tfidf, y_train)
        self._is_trained = True

        # ---- Evaluation --------------------------------------------------
        y_pred = self.classifier.predict(X_test_tfidf)
        print("\n[SarcasmDetector] Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["Not Sarcastic", "Sarcastic"]))

    def detect(self, text: str) -> dict[str, bool | float]:
        """Classify a single text for sarcasm.

        Args:
            text: The input text to analyse.

        Returns:
            A dictionary with two keys:

            * ``sarcasm_detected`` (*bool*) – ``True`` if the predicted
              probability of sarcasm exceeds the configured threshold.
            * ``sarcasm_probability`` (*float*) – The model's predicted
              probability that the text is sarcastic (0.0–1.0).

            If the model has not been trained, returns
            ``{"sarcasm_detected": False, "sarcasm_probability": 0.0}``.
        """
        if not self._is_trained or self.vectorizer is None or self.classifier is None:
            return {"sarcasm_detected": False, "sarcasm_probability": 0.0}

        features = self.vectorizer.transform([text])
        proba = self.classifier.predict_proba(features)[0]

        # Index 1 corresponds to the sarcastic class.
        sarcasm_prob: float = float(proba[1])

        return {
            "sarcasm_detected": sarcasm_prob >= self.threshold,
            "sarcasm_probability": round(sarcasm_prob, 4),
        }

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"SarcasmDetector(threshold={self.threshold}, "
            f"is_trained={self.is_trained})"
        )
