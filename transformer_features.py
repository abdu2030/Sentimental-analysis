"""
transformer_features.py
========================

Provides a transformer-based feature extractor for the sentiment analysis
pipeline, replacing (or augmenting) the legacy TF-IDF representation with
dense 384-dimensional sentence embeddings from ``all-MiniLM-L6-v2``.

The class is designed to be:
  * **Lazy-loaded** – the model is downloaded / loaded into memory only on
    the first call to :meth:`transform`, keeping import time near-zero.
  * **Serializable** – compatible with ``joblib.dump`` / ``joblib.load``.
    Only the model *name* is persisted; the heavyweight model object is
    reloaded automatically on deserialization.
  * **Batch-friendly** – encoding is performed in configurable batches
    (default 64) with an optional progress bar.

Usage
-----
>>> extractor = TransformerFeatureExtractor()
>>> embeddings = extractor.transform(["I love this!", "Terrible product."])
>>> embeddings.shape
(2, 384)
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Graceful optional-dependency handling
# ---------------------------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer

    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    _SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None  # type: ignore[assignment,misc]
    print(
        "[WARNING] 'sentence-transformers' is not installed. "
        "TransformerFeatureExtractor will not be functional. "
        "Install it with:  pip install sentence-transformers"
    )


class TransformerFeatureExtractor:
    """Extract dense sentence embeddings using a pre-trained Sentence-BERT model.

    Parameters
    ----------
    model_name : str, optional
        HuggingFace model identifier.  Defaults to ``"all-MiniLM-L6-v2"``
        which produces 384-dimensional embeddings and offers a strong
        balance between speed and quality.
    batch_size : int, optional
        Number of texts to encode per forward pass (default **64**).
    show_progress_bar : bool, optional
        Whether to display a ``tqdm`` progress bar during encoding
        (default **True**).

    Attributes
    ----------
    model_name : str
        The model identifier stored for (de)serialization.
    batch_size : int
        Batch size used during encoding.
    show_progress_bar : bool
        Progress-bar flag.

    Examples
    --------
    >>> ext = TransformerFeatureExtractor()
    >>> ext.is_loaded
    False
    >>> vecs = ext.transform(["hello world"])
    >>> ext.is_loaded
    True
    >>> vecs.shape
    (1, 384)
    """

    # The embedding dimensionality is fixed for all-MiniLM-L6-v2.
    _EMBEDDING_DIM: int = 384

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
        show_progress_bar: bool = True,
    ) -> None:
        self.model_name: str = model_name
        self.batch_size: int = batch_size
        self.show_progress_bar: bool = show_progress_bar
        self._model: SentenceTransformer | None = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------
    def _load_model(self) -> None:
        """Download / load the Sentence-BERT model into memory.

        Raises
        ------
        RuntimeError
            If ``sentence-transformers`` is not installed.
        """
        if not _SENTENCE_TRANSFORMERS_AVAILABLE:
            raise RuntimeError(
                "Cannot load model: 'sentence-transformers' package is not "
                "installed.  Run:  pip install sentence-transformers"
            )
        print(f"[TransformerFeatureExtractor] Loading model '{self.model_name}' ...")
        self._model = SentenceTransformer(self.model_name)
        print(f"[TransformerFeatureExtractor] Model loaded successfully.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        """Return ``True`` if the underlying model is currently in memory."""
        return self._model is not None

    @staticmethod
    def get_embedding_dim() -> int:
        """Return the dimensionality of the embedding vectors (384)."""
        return TransformerFeatureExtractor._EMBEDDING_DIM

    def transform(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into dense embedding vectors.

        The model is loaded lazily on the first invocation.

        Parameters
        ----------
        texts : list[str]
            Raw text strings to encode.

        Returns
        -------
        np.ndarray
            A 2-D array of shape ``(len(texts), 384)`` with float32
            embeddings.

        Raises
        ------
        RuntimeError
            If ``sentence-transformers`` is not installed.
        ValueError
            If *texts* is empty.
        """
        if not texts:
            raise ValueError("'texts' must be a non-empty list of strings.")

        if not self.is_loaded:
            self._load_model()

        embeddings: np.ndarray = self._model.encode(  # type: ignore[union-attr]
            texts,
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress_bar,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    # ------------------------------------------------------------------
    # Serialization helpers (joblib / pickle)
    # ------------------------------------------------------------------
    def __getstate__(self) -> dict:
        """Prepare instance state for serialization.

        The heavy ``SentenceTransformer`` object is excluded; only the
        model name (and configuration) is stored so that ``joblib.dump``
        produces a small file.
        """
        state = self.__dict__.copy()
        # Do NOT serialize the model object – it is large and may contain
        # CUDA tensors that are not portable across machines.
        state["_model"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore instance state after deserialization.

        The model will be re-loaded lazily on the next call to
        :meth:`transform`.
        """
        self.__dict__.update(state)
        # _model is already None from __getstate__; it will be loaded
        # lazily when transform() is called next.

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"TransformerFeatureExtractor("
            f"model_name={self.model_name!r}, "
            f"batch_size={self.batch_size}, "
            f"loaded={self.is_loaded})"
        )
