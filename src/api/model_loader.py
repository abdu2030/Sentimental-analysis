"""
Thread-safe model loader singleton for the FastAPI application.
Loads the SentimentModule once and caches it in memory.
"""
import threading
from typing import Optional
from src.utils.logger import get_logger

logger = get_logger("ModelLoader")

_model_lock = threading.Lock()
_model_instance = None

def get_model():
    """Returns the globally cached SentimentModule, loading it on first call."""
    global _model_instance
    if _model_instance is None:
        with _model_lock:
            if _model_instance is None:
                logger.info("Loading SentimentModule for API...")
                from sentiment_analysis_model import SentimentModule
                module = SentimentModule()
                module._init_emoji_fallback()
                _model_instance = module
                logger.info("SentimentModule ready for API.")
    return _model_instance

def reset_model():
    """Clears the cached model (for testing or hot-reload)."""
    global _model_instance
    with _model_lock:
        _model_instance = None
    logger.info("Model instance cleared.")
