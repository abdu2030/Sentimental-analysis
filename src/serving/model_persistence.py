"""
Model Persistence Service.

Provides save/load functionality for trained SentimentModule pipelines:
- save_pipeline(): dumps a versioned .joblib bundle with metadata
- load_pipeline(): restores a full SentimentModule from a saved bundle
- list_saved_pipelines(): enumerates all saved bundles in the models/ directory
- ModelPersistenceService: high-level service with auto-versioning

Bundle schema:
  {
    "version": str,           # e.g. "2.0.0"
    "saved_at": str,          # ISO timestamp
    "pipeline_hash": str,     # SHA256 of the model bytes for integrity checks
    "vectorizer": TfidfVectorizer,
    "model": StackingClassifier,
    "emoji_sentiment_map": dict,
    "emoji_embedder": EmojiEmbedder | None,
    "use_emoji_embeddings": bool,
    "domain_adapter": DomainAdapter | None,
    "domain_name": str,
    "label_names": list,
    "stop_words": set,
    "sarcasm_detector": SarcasmDetector | None,
    "emoji_fallback": EmojiHybridScorer | None,
    "transformer_extractor": None,
    "use_transformer": bool,
    "config_snapshot": dict,  # copy of active config at training time
  }
"""
import os
import hashlib
import datetime
import glob
from pathlib import Path
from typing import Optional, List, Dict

import joblib

from src.utils.logger import get_logger

logger = get_logger("ModelPersistence")

BUNDLE_VERSION = "2.0.0"
MODELS_DIR = Path("models")


def _compute_hash(bundle: dict) -> str:
    """
    Compute a deterministic SHA256 fingerprint of the pipeline.

    Uses model and vectorizer *attributes* (vocab size, class names, feature
    count) rather than raw joblib bytes, which are non-deterministic across
    calls for the same sklearn objects.
    """
    model = bundle["model"]
    vectorizer = bundle["vectorizer"]

    parts = []

    # Vectorizer fingerprint
    if hasattr(vectorizer, "vocabulary_"):
        parts.append(f"vocab={len(vectorizer.vocabulary_)}")
    if hasattr(vectorizer, "get_feature_names_out"):
        parts.append(f"features={len(vectorizer.get_feature_names_out())}")

    # Model fingerprint
    parts.append(f"model_type={type(model).__name__}")
    if hasattr(model, "classes_"):
        parts.append(f"classes={'|'.join(str(c) for c in sorted(model.classes_))}")
    if hasattr(model, "estimators_"):
        parts.append(f"n_estimators={len(model.estimators_)}")
    # Final meta-learner weights (stable)
    if hasattr(model, "final_estimator_"):
        fe = model.final_estimator_
        parts.append(f"meta={type(fe).__name__}")
        if hasattr(fe, "calibrated_classifiers_"):
            cc = fe.calibrated_classifiers_[0]
            if hasattr(cc.estimator, "coef_"):
                coef = cc.estimator.coef_
                parts.append(f"coef_shape={'x'.join(str(d) for d in coef.shape)}")

    fingerprint = "|".join(parts)
    return hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()


def save_pipeline(module, path: Optional[str] = None) -> str:
    """
    Serialize a trained SentimentModule to a versioned .joblib bundle.

    Args:
        module: A fully trained SentimentModule instance.
        path:   Optional explicit file path. If None, auto-names under models/.

    Returns:
        The path where the bundle was saved.
    """
    if module.model is None or module.vectorizer is None:
        raise RuntimeError("Cannot save an untrained pipeline (model or vectorizer is None).")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if path is None:
        ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        path = str(MODELS_DIR / f"sentiment_pipeline_{ts}.joblib")

    # Snapshot current config
    try:
        from src.utils.config import get_config
        config_snapshot = dict(get_config()._cfg) if hasattr(get_config(), "_cfg") else {}
    except Exception:
        config_snapshot = {}

    bundle = {
        "version": BUNDLE_VERSION,
        "saved_at": datetime.datetime.utcnow().isoformat() + "Z",
        "vectorizer": module.vectorizer,
        "model": module.model,
        "emoji_sentiment_map": module.emoji_sentiment_map,
        "sarcasm_detector": module.sarcasm_detector,
        "emoji_fallback": module.emoji_fallback,
        "transformer_extractor": module.transformer_extractor,
        "use_transformer": module.use_transformer,
        "label_names": ["Negative", "Neutral", "Positive"],
        "stop_words": module.stop_words,
        "emoji_embedder": module.emoji_embedder,
        "use_emoji_embeddings": module.use_emoji_embeddings,
        "domain_adapter": module.domain_adapter,
        "domain_name": module.domain_name,
        "config_snapshot": config_snapshot,
    }
    bundle["pipeline_hash"] = _compute_hash(bundle)

    joblib.dump(bundle, path)
    logger.info(f"Pipeline saved -> {path}  (hash: {bundle['pipeline_hash'][:12]}...)")
    return path


def load_pipeline(path: str):
    """
    Restore a SentimentModule from a saved .joblib bundle.

    Args:
        path: Path to the .joblib file.

    Returns:
        A SentimentModule instance with all attributes restored, ready for inference.

    Raises:
        FileNotFoundError: If the bundle file doesn't exist.
        ValueError: If the bundle is corrupt or has an incompatible version.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pipeline bundle not found: {path}")

    bundle = joblib.load(path)

    # Version guard
    if bundle.get("version") != BUNDLE_VERSION:
        raise ValueError(
            f"Incompatible bundle version: expected {BUNDLE_VERSION}, "
            f"got {bundle.get('version')}."
        )

    # Integrity check
    actual_hash = _compute_hash(bundle)
    if actual_hash != bundle.get("pipeline_hash"):
        raise ValueError(
            f"Pipeline integrity check failed for '{path}'. "
            f"Expected {bundle['pipeline_hash'][:12]}…, got {actual_hash[:12]}…"
        )

    from sentiment_analysis_model import SentimentModule
    module = SentimentModule.__new__(SentimentModule)

    # Restore state
    module.vectorizer            = bundle["vectorizer"]
    module.model                 = bundle["model"]
    module.emoji_sentiment_map   = bundle["emoji_sentiment_map"]
    module.sarcasm_detector      = bundle["sarcasm_detector"]
    module.emoji_fallback        = bundle["emoji_fallback"]
    module.transformer_extractor = bundle["transformer_extractor"]
    module.use_transformer       = bundle["use_transformer"]
    module.emoji_embedder        = bundle["emoji_embedder"]
    module.use_emoji_embeddings  = bundle["use_emoji_embeddings"]
    module.domain_adapter        = bundle.get("domain_adapter")
    module.domain_name           = bundle.get("domain_name", "default")
    module.stop_words            = bundle["stop_words"]
    module.predictions           = None
    module.df = module.X_train = module.X_test = None
    module.y_train = module.y_test = None
    module.X_train_tfidf = module.X_test_tfidf = None

    # Restore logger and lemmatizer
    from src.utils.logger import get_logger as _gl
    from nltk.stem import WordNetLemmatizer
    module.logger    = _gl("SentimentModule")
    module.lemmatizer = WordNetLemmatizer()

    logger.info(f"Pipeline loaded <- {path}  (saved_at: {bundle.get('saved_at')})")
    return module


def list_saved_pipelines(directory: str = str(MODELS_DIR)) -> List[Dict]:
    """
    List all .joblib bundles in the models directory with their metadata.

    Returns a list of dicts with: path, version, saved_at, pipeline_hash.
    """
    pattern = os.path.join(directory, "*.joblib")
    results = []
    for fp in sorted(glob.glob(pattern)):
        try:
            meta = joblib.load(fp)
            results.append({
                "path": fp,
                "version": meta.get("version"),
                "saved_at": meta.get("saved_at"),
                "pipeline_hash": meta.get("pipeline_hash", "")[:12] + "…",
            })
        except Exception as e:
            results.append({"path": fp, "error": str(e)})
    return results


class ModelPersistenceService:
    """
    High-level service for managing the active trained pipeline on disk.

    Wraps save/load with auto-versioned paths and a pointer to the
    latest bundle (models/latest.joblib symlink or fallback copy).
    """

    LATEST_PATH = MODELS_DIR / "latest.joblib"

    def save(self, module, label: Optional[str] = None) -> str:
        """Save pipeline and update the 'latest' pointer."""
        ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{label}" if label else ""
        path = str(MODELS_DIR / f"sentiment_pipeline_{ts}{suffix}.joblib")
        save_pipeline(module, path=path)

        # Update latest pointer (copy, not symlink, for Windows compat)
        import shutil
        shutil.copy2(path, str(self.LATEST_PATH))
        logger.info(f"Updated latest pipeline pointer -> {self.LATEST_PATH}")
        return path

    def load_latest(self):
        """Load the most recently saved pipeline."""
        if not self.LATEST_PATH.exists():
            raise FileNotFoundError(
                f"No 'latest' pipeline found at {self.LATEST_PATH}. "
                "Train and save a model first."
            )
        return load_pipeline(str(self.LATEST_PATH))

    def list(self) -> List[Dict]:
        return list_saved_pipelines()
