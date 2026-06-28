"""
transformer_features.py
========================

Provides a transformer-based feature extractor for the sentiment analysis
pipeline, replacing (or augmenting) the legacy TF-IDF representation with
dense 384-dimensional sentence embeddings from ``all-MiniLM-L6-v2``.

Uses HuggingFace ``transformers`` and ``torch`` directly to bypass
native library import issues (e.g. Access Violations on sentence-transformers).
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    from transformers import AutoTokenizer, AutoModel
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _TRANSFORMERS_AVAILABLE = False
    print(
        "[WARNING] 'transformers' or 'torch' is not installed. "
        "TransformerFeatureExtractor will not be functional."
    )


class TransformerFeatureExtractor:
    """Extract dense sentence embeddings using a pre-trained Sentence-BERT model."""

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
        self._tokenizer = None
        self._model = None

    def _load_model(self) -> None:
        if not _TRANSFORMERS_AVAILABLE:
            raise RuntimeError(
                "Cannot load model: 'transformers' or 'torch' package is not installed."
            )
        repo_name = self.model_name
        if "/" not in repo_name:
            repo_name = f"sentence-transformers/{repo_name}"

        print(f"[TransformerFeatureExtractor] Loading tokenizer & model '{repo_name}' ...")
        self._tokenizer = AutoTokenizer.from_pretrained(repo_name)
        self._model = AutoModel.from_pretrained(repo_name)
        self._model.eval()
        print(f"[TransformerFeatureExtractor] Model loaded successfully.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @staticmethod
    def get_embedding_dim() -> int:
        return TransformerFeatureExtractor._EMBEDDING_DIM

    def transform(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("'texts' must be a non-empty list of strings.")

        if not self.is_loaded:
            self._load_model()

        embeddings_list = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            encoded_input = self._tokenizer(
                batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            with torch.no_grad():
                model_output = self._model(**encoded_input)
            
            # Mean Pooling
            token_embeddings = model_output[0]
            attention_mask = encoded_input["attention_mask"]
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            batch_embeddings = sum_embeddings / sum_mask

            embeddings_list.append(batch_embeddings.cpu().numpy())

        return np.vstack(embeddings_list).astype(np.float32)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_model"] = None
        state["_tokenizer"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def __repr__(self) -> str:
        return (
            f"TransformerFeatureExtractor("
            f"model_name={self.model_name!r}, "
            f"batch_size={self.batch_size}, "
            f"loaded={self.is_loaded})"
        )
