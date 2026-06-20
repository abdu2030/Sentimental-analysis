from typing import Dict, Any, List, Tuple
from sentiment_analysis_model import SentimentModule
from src.utils.logger import get_logger

logger = get_logger("Explainability")

class PerturbationExplainer:
    """Model-agnostic explainer that calculates word attributions using perturbation."""
    
    def __init__(self, module: SentimentModule):
        self.module = module
        
    def explain(self, text: str) -> Dict[str, Any]:
        """Explain the prediction for a given text by removing words sequentially."""
        if self.module.model is None or self.module.vectorizer is None:
            raise RuntimeError("Model is not trained. Train the model before calling explain().")
            
        # Get original prediction
        original_res = self.module.predict(text)
        predicted_class = original_res["sentiment"]
        
        # If ambiguous/rejected, we use the raw sentiment for explanation
        if predicted_class == "Ambiguous":
            predicted_class = original_res.get("raw_sentiment", "Neutral")
            
        original_prob = original_res["probabilities"][predicted_class]
        
        # Tokenize cleaned text to find which words were actually processed
        cleaned_text = original_res["cleaned_text"]
        words = cleaned_text.split()
        
        attributions: List[Tuple[str, float]] = []
        
        # Sequentially perturb each word
        seen_words = set()
        for idx, word in enumerate(words):
            # Skip duplicate words to avoid redundant calculations
            if word in seen_words:
                continue
            seen_words.add(word)
            
            # Skip emoji sentiment tags appended at the end
            if word.startswith("emoji_"):
                continue
                
            # Create perturbed sentence without the current word
            perturbed_words = [w for i, w in enumerate(words) if w != word]
            perturbed_text = " ".join(perturbed_words)
            
            # Predict on perturbed text
            perturbed_res = self.module.predict(perturbed_text)
            perturbed_prob = perturbed_res["probabilities"][predicted_class]
            
            # Calculate attribution score (drop in probability when word is removed)
            attribution_score = float(original_prob - perturbed_prob)
            attributions.append((word, round(attribution_score, 4)))
            
        # Sort attributions by absolute score descending
        attributions.sort(key=lambda x: abs(x[1]), reverse=True)
        
        explanation = {
            "text": text,
            "cleaned_text": cleaned_text,
            "predicted_sentiment": original_res["sentiment"],
            "raw_sentiment": predicted_class,
            "confidence": original_res["score"],
            "attributions": attributions
        }
        
        logger.info(f"Generated explanation for input text. Top feature: {attributions[0] if attributions else 'None'}")
        return explanation
