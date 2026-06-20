import json
import re
from typing import Dict
from src.utils.logger import get_logger

logger = get_logger("SlangNormalizer")

class SlangNormalizer:
    """Normalizes common social media slang/acronyms into their full forms."""
    
    def __init__(self, slang_map_path: str = None):
        self.slang_map: Dict[str, str] = {}
        if slang_map_path:
            try:
                with open(slang_map_path, "r", encoding="utf-8") as f:
                    self.slang_map = json.load(f)
                logger.info(f"Loaded {len(self.slang_map)} slang mapping entries.")
            except Exception as e:
                logger.warning(f"Could not load slang map from {slang_map_path}: {e}")

    def normalize(self, text: str) -> str:
        """Replaces slang terms in text, preserving surrounding punctuation."""
        if not text or not self.slang_map:
            return text
            
        words = text.split()
        normalized_words = []
        
        for word in words:
            # Match leading non-word characters, the core word, and trailing non-word characters
            match = re.match(r"^([^\w]*)(.*?)([^\w]*)$", word)
            if match:
                prefix, core, suffix = match.groups()
                core_lower = core.lower()
                if core_lower in self.slang_map:
                    normalized_core = self.slang_map[core_lower]
                    normalized_words.append(f"{prefix}{normalized_core}{suffix}")
                else:
                    normalized_words.append(word)
            else:
                normalized_words.append(word)
                
        return " ".join(normalized_words)
