import string
from typing import Set

class NegationHandler:
    """
    Handles tagging of words following negations to preserve sentiment context in bag-of-words models.
    Example: "not good" -> "not not_good"
    """
    
    def __init__(self, prefix: str = "not_", negation_words: Set[str] = None, stop_words: Set[str] = None, window_size: int = 5):
        self.prefix = prefix
        self.window_size = window_size
        
        if negation_words is not None:
            self.negation_words = negation_words
        else:
            self.negation_words = {
                "not", "no", "never", "neither", "nor", "none", "nobody", 
                "nowhere", "nothing", "cant", "cannot", "shant", "wont", 
                "dont", "shouldnt", "wouldnt", "couldnt", "didnt", "hasnt", 
                "havent", "hadnt", "isnt", "arent", "wasnt", "werent", 
                "donts", "didnts", "doesnt", "havent", "hasnt", "hadnt"
            }
        
        if stop_words is not None:
            self.stop_words = stop_words
        else:
            self.stop_words = {"but", "however", "although", "yet", "nevertheless", "though", "nonetheless"}
            
        self.clause_punctuation = {".", ",", "?", "!", ";", ":"}

    def handle_negation(self, text: str) -> str:
        """
        Analyzes text and tags words following negations with the prefix.
        Negation is stopped by:
        - Adversative conjunctions (e.g. 'but', 'however')
        - Clause boundaries (e.g. '.', ',', '!')
        - Reaching the maximum window size
        """
        if not text:
            return ""
            
        words = text.split()
        negated = False
        negation_countdown = 0
        new_words = []
        
        for word in words:
            # Clean punctuation from the word to check if it's a stop word or negation
            clean_word = word.translate(str.maketrans('', '', string.punctuation)).strip()
            
            # Check if this word resets the negation state
            if clean_word in self.stop_words:
                negated = False
                negation_countdown = 0
                
            if negated and clean_word:
                if word.startswith("emoji_") or word.startswith("http") or word.startswith("@"):
                    new_words.append(word)
                else:
                    new_words.append(f"{self.prefix}{word}")
                negation_countdown -= 1
                if negation_countdown <= 0:
                    negated = False
            else:
                new_words.append(word)
                
            # Check if this word starts a negation state
            if clean_word in self.negation_words or word.endswith("n't"):
                negated = True
                negation_countdown = self.window_size
                
            # Reset negation state on clause-level punctuation
            if any(char in self.clause_punctuation for char in word):
                negated = False
                negation_countdown = 0
                
        return " ".join(new_words)
