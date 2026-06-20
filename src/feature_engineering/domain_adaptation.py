import os
import json
import numpy as np
from typing import Dict, List
from src.utils.logger import get_logger

logger = get_logger("DomainAdaptation")

class DomainAdapter:
    """
    Handles domain adaptation via custom modular lexicons (words and emojis).
    Extracts positive and negative word-override features of shape (2,).
    """
    
    def __init__(self, domain_name: str = None, domains_dir: str = "data/external/domains"):
        self.domain_name = domain_name
        self.emoji_overrides: Dict[str, float] = {}
        self.word_overrides: Dict[str, float] = {}
        
        if domain_name and domain_name != "default":
            config_path = os.path.join(domains_dir, f"{domain_name}.json")
            if os.path.exists(config_path):
                try:
                    with open(config_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        self.emoji_overrides = data.get("emoji_overrides", {})
                        self.word_overrides = data.get("word_overrides", {})
                    logger.info(f"Loaded domain adaptation config for '{domain_name}': "
                                f"{len(self.emoji_overrides)} emoji overrides, "
                                f"{len(self.word_overrides)} word overrides.")
                except Exception as e:
                    logger.warning(f"Could not load domain config from {config_path}: {e}")
            else:
                logger.warning(f"Domain config not found at {config_path}. Falling back to default.")

    def apply_emoji_overrides(self, emoji_sentiment_map: Dict[str, float]):
        """Modifies emoji_sentiment_map in-place to apply domain-specific scores."""
        if not self.emoji_overrides:
            return
        for char, score in self.emoji_overrides.items():
            emoji_sentiment_map[char] = score
        logger.info(f"Applied {len(self.emoji_overrides)} domain-specific emoji overrides.")

    def extract_features(self, text: str) -> np.ndarray:
        """Extracts 2D dense feature [pos_score_sum, neg_score_sum] using word overrides."""
        if not text or not self.word_overrides:
            return np.array([0.0, 0.0])
            
        words = text.lower().split()
        pos_sum = 0.0
        neg_sum = 0.0
        
        for word in words:
            if word in self.word_overrides:
                score = self.word_overrides[word]
                if score > 0:
                    pos_sum += score
                else:
                    neg_sum += abs(score)
                    
        return np.array([pos_sum, neg_sum])

    def transform_batch(self, texts: List[str]) -> np.ndarray:
        """Transforms a batch of texts into an (N, 2) matrix of domain-specific lexicon features."""
        features = [self.extract_features(text) for text in texts]
        return np.vstack(features)
