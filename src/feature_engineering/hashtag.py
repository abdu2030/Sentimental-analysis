import re
import nltk
from src.utils.logger import get_logger

logger = get_logger("HashtagParser")

# Lazily loaded word set
_word_set = None

def _get_word_set():
    global _word_set
    if _word_set is None:
        try:
            nltk.data.find('corpora/words')
        except LookupError:
            logger.info("NLTK words corpus not found. Downloading...")
            nltk.download('words')
        from nltk.corpus import words
        _word_set = set(w.lower() for w in words.words())
    return _word_set

class HashtagParser:
    """Parses and segments hashtags in social media text into individual words."""
    
    def __init__(self):
        try:
            _get_word_set()
        except Exception as e:
            logger.warning(f"Failed to load NLTK words corpus: {e}")

    def segment_word(self, s: str) -> list:
        """Segments a lowercase string into a list of valid words using backtracking."""
        word_set = _get_word_set()
        memo = {}
        
        def solve(s_str: str) -> list:
            if not s_str:
                return []
            if s_str in memo:
                return memo[s_str]
                
            best_split = None
            for i in range(1, len(s_str) + 1):
                prefix = s_str[:i]
                if prefix in word_set or len(prefix) == 1:
                    if len(prefix) == 1 and prefix not in {'a', 'i'}:
                        if i < len(s_str):
                            continue
                            
                    suffix = s_str[i:]
                    if not suffix:
                        best_split = [prefix]
                        break
                        
                    suffix_split = solve(suffix)
                    if suffix_split is not None:
                        candidate = [prefix] + suffix_split
                        if best_split is None or len(candidate) < len(best_split):
                            best_split = candidate
                            
            memo[s_str] = best_split
            return best_split

        res = solve(s)
        return res if res is not None else [s]

    def split_hashtag(self, hashtag: str) -> str:
        """Splits a single hashtag string into a space-separated string of words."""
        ht = hashtag.lstrip("#")
        if not ht:
            return ""
            
        # 1. CamelCase/TitleCase split
        words = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+', ht)
        if not words:
            words = [ht]
            
        if len(words) > 1:
            return " ".join(words)
            
        # 2. Lexicon-based split for lowercase
        segmented = self.segment_word(ht.lower())
        return " ".join(segmented)

    def parse_and_replace(self, text: str) -> str:
        """Finds all hashtags in text and replaces them with their split word forms."""
        if not text:
            return ""
            
        hashtag_pattern = r'#\w+'
        
        def replace_match(match):
            hashtag = match.group(0)
            split_words = self.split_hashtag(hashtag)
            return split_words
            
        return re.sub(hashtag_pattern, replace_match, text)
