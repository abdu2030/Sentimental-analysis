import pandas as pd
import numpy as np
import emoji
from typing import Dict, List
from src.utils.logger import get_logger

logger = get_logger("EmojiEmbeddings")

class EmojiEmbedder:
    """
    Extracts dense sentiment-based embedding vectors for emojis from Emoji Sentiment Data.
    Returns a 3-dimensional vector [P(Positive), P(Neutral), P(Negative)].
    """
    
    def __init__(self, csv_path: str = None, emoji_fallback = None):
        self.emoji_vectors: Dict[str, np.ndarray] = {}
        self.emoji_fallback = emoji_fallback
        
        if csv_path:
            try:
                self._load_emoji_vectors(csv_path)
            except Exception as e:
                logger.warning(f"Could not load emoji embeddings CSV from {csv_path}: {e}")
                
    def _load_emoji_vectors(self, csv_path: str):
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            char = row.get("Emoji")
            if not isinstance(char, str) or not char:
                continue
            
            neg = float(row.get("Negative", 0))
            neu = float(row.get("Neutral", 0))
            pos = float(row.get("Positive", 0))
            total = neg + neu + pos
            
            if total > 0:
                vector = np.array([pos / total, neu / total, neg / total])
            else:
                vector = np.array([0.0, 0.0, 0.0])
                
            self.emoji_vectors[char] = vector
            
        logger.info(f"Loaded {len(self.emoji_vectors)} emoji embedding vectors.")
        
    def get_emoji_vector(self, char: str) -> np.ndarray:
        """Get 3D sentiment embedding vector for a single emoji."""
        if char in self.emoji_vectors:
            return self.emoji_vectors[char]
            
        if self.emoji_fallback is not None:
            score = self.emoji_fallback.score_emoji(char)
            if score is not None:
                abs_score = abs(score)
                if score > 0:
                    return np.array([abs_score, 1.0 - abs_score, 0.0])
                else:
                    return np.array([0.0, 1.0 - abs_score, abs_score])
                    
        return np.array([0.0, 0.0, 0.0])
        
    def extract_features(self, text: str) -> np.ndarray:
        """Extract average emoji sentiment embedding vector from text. Returns 3D vector."""
        emojis_found = emoji.emoji_list(str(text))
        if not emojis_found:
            return np.array([0.0, 0.0, 0.0])
            
        vectors = []
        for item in emojis_found:
            char = item["emoji"]
            vectors.append(self.get_emoji_vector(char))
            
        if not vectors:
            return np.array([0.0, 0.0, 0.0])
            
        return np.mean(vectors, axis=0)

    def transform_batch(self, texts: List[str]) -> np.ndarray:
        """Transform a list of texts into an (N, 3) matrix of emoji embeddings."""
        features = [self.extract_features(text) for text in texts]
        return np.vstack(features)
