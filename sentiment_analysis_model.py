"""
Sentiment Analysis Module - v2.0

Upgraded from binary (Positive/Negative) to 3-class (Positive/Neutral/Negative)
with sarcasm detection, expanded emoji coverage, optional transformer features,
refreshed training data, and enhanced evaluation.

Label scheme:  0 = Negative,  1 = Neutral,  2 = Positive

Training data (7 sources):
    1. Sentiment140       : 50K balanced tweets           (word-based signal)
    2. TweetEval sentiment: ~45K labeled tweets w/ neutral (word-based signal)
    3. 1K Emoji Tweets    : 1K labeled emoji tweets        (emoji signal)
    4. TweetEval emoji    : mapped via Emoji Sentiment CSV  (emoji signal)
    5. SST-2              : ~67K phrase-level labels        (linguistic diversity)
    6. Twitter Financial  : ~12K 3-class tweets             (domain diversity)
    7. (Future sources)   : plug in via DataLoader

Pipeline:
    Emoji-Aware Preprocessing (8 steps + tag injection)
    -> TF-IDF (unigrams + bigrams)  [+ optional 384-dim transformer embeddings]
    -> Stacking Classifier: LR + NB -> CalibratedSVM (passthrough=True)
    -> SMOTE for class balancing (optional)

Prediction (Hybrid):
    Sarcasm check -> if sarcastic, emoji weight = 0
    ML model score (65%) + Emoji CSV/fallback score (35%)
    Falls back to ML-only when no emojis are present in input.
"""

import re
import string
import warnings
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import nltk
import emoji
import joblib

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from src.utils.logger import get_logger


from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import StackingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# == LABEL CONSTANTS ==========================================================─
LABEL_NEGATIVE = 0
LABEL_NEUTRAL  = 1
LABEL_POSITIVE = 2
LABEL_NAMES    = ["Negative", "Neutral", "Positive"]


class SentimentModule:
    """
    Sentiment Analysis Module - v2.0  (3-class: Positive / Neutral / Negative)

    Upgrades over v1.0:
        - 3-class classification (Negative=0, Neutral=1, Positive=2)
        - SMOTE class balancing on TF-IDF features
        - class_weight='balanced' on LR and SVM
        - Sarcasm detection pre-classifier
        - Emoji fallback scoring via VADER for uncovered emojis
        - Optional sentence-transformer embeddings (384-dim)
        - Refreshed training data (SST-2, Twitter Financial News)
        - CalibratedClassifierCV for probability estimation
        - Enhanced evaluation (ROC-AUC, calibration, latency)
        - Model serialization via joblib
    """

    def __init__(self,
                 sentiment140_path=None,
                 emoji_csv_path=None,
                 emoji_tweets_path=None,
                 use_smote=None,
                 use_transformer=None):
        from src.utils.config import get_config
        config = get_config()
        self.sentiment140_path = sentiment140_path or config.get("paths.sentiment140_path")
        self.emoji_csv_path    = emoji_csv_path or config.get("paths.emoji_lexicon_path")
        self.emoji_tweets_path = emoji_tweets_path or config.get("paths.emoji_tweets_path")
        self.use_smote         = use_smote if use_smote is not None else config.get("data.use_smote", True)
        self.use_transformer   = use_transformer if use_transformer is not None else config.get("data.use_transformer", False)
        self.negation_handling = config.get("preprocessing.negation_handling", False)
        self.use_emoji_embeddings = config.get("data.use_emoji_embeddings", True)
        self.slang_normalization = config.get("preprocessing.slang_normalization", False)
        self.slang_map_path      = config.get("paths.slang_map_path")
        self.parse_hashtags      = config.get("preprocessing.parse_hashtags", False)
        self.domain_name         = config.get("preprocessing.domain", "default")

        self.logger = get_logger("SentimentModule")

        self.df                = None
        self.X_train           = None
        self.X_test            = None
        self.y_train           = None
        self.y_test            = None
        self.X_train_tfidf     = None
        self.X_test_tfidf      = None
        self.vectorizer        = None
        self.model             = None
        self.predictions       = None

        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

        # Load emoji sentiment map - stores numeric scores (float, -1 to +1)
        self.emoji_sentiment_map = self._load_emoji_sentiment_map(emoji_csv_path)

        # Sarcasm detector (lazy init)
        self.sarcasm_detector = None

        # Emoji fallback scorer (lazy init)
        self.emoji_fallback = None

        # Transformer feature extractor (lazy init)
        self.transformer_extractor = None

        # Emoji embedder (lazy init)
        self.emoji_embedder = None

        # Initialize Negation Handler if enabled
        if self.negation_handling:
            from src.preprocessing.negation import NegationHandler
            self.negation_handler = NegationHandler(prefix="not_")

        # Initialize Slang Normalizer if enabled
        if self.slang_normalization:
            from src.preprocessing.slang import SlangNormalizer
            self.slang_normalizer = SlangNormalizer(slang_map_path=self.slang_map_path)

        # Initialize Hashtag Parser if enabled
        if self.parse_hashtags:
            from src.feature_engineering.hashtag import HashtagParser
            self.hashtag_parser = HashtagParser()

        # Initialize Domain Adapter
        from src.feature_engineering.domain_adaptation import DomainAdapter
        self.domain_adapter = DomainAdapter(domain_name=self.domain_name)
        # Apply domain-specific emoji score overrides
        self.domain_adapter.apply_emoji_overrides(self.emoji_sentiment_map)

        self.logger.info("SentimentModule v2.0 ready (3-class: Positive / Neutral / Negative).")
        self.logger.info(f"Sentiment140 path : {self.sentiment140_path}")
        self.logger.info(f"Emoji map loaded  : {len(self.emoji_sentiment_map)} emojis scored")
        self.logger.info(f"SMOTE enabled     : {self.use_smote}")
        self.logger.info(f"Transformers      : {self.use_transformer}")
        self.logger.info(f"Negation Handling : {self.negation_handling}")
        self.logger.info(f"Emoji Embeddings  : {self.use_emoji_embeddings}")
        self.logger.info(f"Slang Normalization: {self.slang_normalization}")
        self.logger.info(f"Parse Hashtags    : {self.parse_hashtags}")
        self.logger.info(f"Domain Adaptation : {self.domain_name}")

    # == EMOJI SENTIMENT MAP ==================================================─

    def _load_emoji_sentiment_map(self, csv_path):
        """
        Load Emoji Sentiment Ranking CSV and build a {emoji_char: float_score} dict.
        score = (Positive - Negative) / (Positive + Neutral + Negative), range (-1, +1).

        Preprocessing:
          1. Drop non-emoji characters (box drawings, symbols, etc.)
          2. Drop rows where Occurrences < 50 (statistically unreliable)
          3. Compute and store numeric score for every passing emoji
        """
        emoji_map = {}
        try:
            df = pd.read_csv(csv_path, encoding='utf-8')
            df = df[["Emoji", "Occurrences", "Negative", "Neutral", "Positive"]].copy()
            df = df[df["Emoji"].apply(lambda c: emoji.is_emoji(str(c).strip()))]
            df = df[df["Occurrences"] >= 50]
            total = df["Negative"] + df["Neutral"] + df["Positive"]
            df["score"] = (df["Positive"] - df["Negative"]) / total
            for _, row in df.iterrows():
                emoji_map[str(row["Emoji"]).strip()] = float(row["score"])
        except FileNotFoundError:
            self.logger.warning(f"Emoji CSV not found at '{csv_path}'. Skipping.")
        except Exception as e:
            self.logger.warning(f"Could not load emoji CSV - {e}. Skipping.")
        return emoji_map


    # == SARCASM DETECTOR ======================================================

    def _init_sarcasm_detector(self):
        """Initialize and train the sarcasm detector module."""
        print("\n== Initializing Sarcasm Detector ==")
        try:
            from sarcasm_detector import SarcasmDetector
            self.sarcasm_detector = SarcasmDetector()
            self.sarcasm_detector.train()
        except Exception as e:
            print(f"  Warning: Sarcasm detector failed to initialize - {e}")
            self.sarcasm_detector = None

    # == EMOJI FALLBACK ========================================================

    def _init_emoji_fallback(self):
        """Initialize the VADER-based emoji fallback scorer."""
        print("\n== Initializing Emoji Fallback Scorer ==")
        try:
            from emoji_fallback import EmojiFallbackScorer
            self.emoji_fallback = EmojiFallbackScorer()
            print(f"  Emoji fallback ready (VADER-based, covers full Unicode set)")
        except Exception as e:
            print(f"  Warning: Emoji fallback failed to initialize - {e}")
            self.emoji_fallback = None

    def _init_emoji_embedder(self):
        """Initialize the dense emoji sentiment embedder."""
        if self.emoji_embedder is None:
            self._init_emoji_fallback()
            from src.feature_engineering.emoji_embeddings import EmojiEmbedder
            self.emoji_embedder = EmojiEmbedder(
                csv_path=self.emoji_csv_path,
                emoji_fallback=self.emoji_fallback
            )

    # == TRANSFORMER FEATURES ================================================─

    def _init_transformer(self):
        """Initialize the sentence-transformer feature extractor."""
        if not self.use_transformer:
            return
        print("\n== Initializing Transformer Feature Extractor ==")
        try:
            from transformer_features import TransformerFeatureExtractor
            self.transformer_extractor = TransformerFeatureExtractor()
            print(f"  Transformer model: all-MiniLM-L6-v2 (384-dim)")
        except Exception as e:
            print(f"  Warning: Transformer features unavailable - {e}")
            self.transformer_extractor = None
            self.use_transformer = False

    # == DATA LOADING ==========================================================

    def combine_datasets(self, sample_size=50000):
        """Load and combine all training datasets using the unified DataLoader."""
        print("\n== Loading Training Data ==")
        try:
            from data_loader import DataLoader
            loader = DataLoader(
                sentiment140_path=self.sentiment140_path,
                emoji_csv_path=self.emoji_csv_path,
                emoji_tweets_path=self.emoji_tweets_path,
                emoji_sentiment_map=self.emoji_sentiment_map
            )
            self.df = loader.combine_all(sentiment140_sample_size=sample_size)
        except Exception as e:
            print(f"  DataLoader failed ({e}), falling back to legacy loading...")
            self._combine_datasets_legacy(sample_size)

    def _combine_datasets_legacy(self, sample_size=50000):
        """Fallback: load datasets using built-in methods (backward compat)."""
        s140      = self._load_sentiment140_legacy(sample_size)
        tweeteval = self._load_tweeteval_legacy()
        emoji_1k  = self._load_emoji_tweets_legacy()

        combined = pd.concat([s140, tweeteval, emoji_1k], ignore_index=True)
        combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

        self._print_distribution(combined)
        self.df = combined

    def _load_sentiment140_legacy(self, sample_size=50000):
        """Load and sample Sentiment140 from local CSV (legacy, 3-class labels)."""
        print(f"\n[1/?] Loading Sentiment140 - sampling {sample_size} tweets...")
        s140 = pd.read_csv(
            self.sentiment140_path, encoding='latin-1', header=None,
            names=["sentiment", "id", "date", "flag", "user", "text"]
        )
        # Map to 3-class: 0->Negative(0), 4->Positive(2)
        s140["sentiment"] = s140["sentiment"].map({0: LABEL_NEGATIVE, 4: LABEL_POSITIVE})
        s140 = s140[["text", "sentiment"]].dropna()
        half = sample_size // 2
        pos = s140[s140["sentiment"] == LABEL_POSITIVE].sample(half, random_state=42)
        neg = s140[s140["sentiment"] == LABEL_NEGATIVE].sample(half, random_state=42)
        result = pd.concat([pos, neg])
        print(f"    Loaded: {len(result)} rows")
        return result

    def _load_tweeteval_legacy(self):
        """Load TweetEval sentiment with neutrals (legacy, 3-class labels)."""
        print("\n[2/?] Loading TweetEval sentiment from HuggingFace...")
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Run: pip install datasets")
        dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        frames = [dataset[s].to_pandas() for s in ["train", "validation", "test"]]
        df = pd.concat(frames, ignore_index=True)
        # Keep neutrals! Map: 0->Neg, 1->Neutral, 2->Positive
        df["sentiment"] = df["label"].map(
            {0: LABEL_NEGATIVE, 1: LABEL_NEUTRAL, 2: LABEL_POSITIVE}
        )
        df = df.rename(columns={"label": "_label"})[["text", "sentiment"]].dropna()
        print(f"    Loaded: {len(df)} rows")
        return df

    def _load_emoji_tweets_legacy(self):
        """Load the 1K labeled emoji tweets dataset (legacy, 3-class labels)."""
        print(f"\n[3/?] Loading 1K emoji tweets dataset...")
        try:
            df = pd.read_csv(self.emoji_tweets_path, index_col=0)
            df = df[["sentiment", "post"]].rename(columns={"post": "text"}).dropna()
            df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower().map(
                {"positive": LABEL_POSITIVE, "negative": LABEL_NEGATIVE,
                 "1": LABEL_POSITIVE, "0": LABEL_NEGATIVE}
            )
            df = df.dropna(subset=["sentiment"])
            df["sentiment"] = df["sentiment"].astype(int)
            print(f"    Loaded: {len(df)} rows")
            return df
        except FileNotFoundError:
            print(f"  Warning: Emoji tweets CSV not found. Skipping.")
            return pd.DataFrame(columns=["text", "sentiment"])

    def _print_distribution(self, df):
        """Print class distribution for a combined dataset."""
        total = len(df)
        neg = (df['sentiment'] == LABEL_NEGATIVE).sum()
        neu = (df['sentiment'] == LABEL_NEUTRAL).sum()
        pos = (df['sentiment'] == LABEL_POSITIVE).sum()
        print(f"\nCombined total  : {total} rows")
        print(f"Positive (2)    : {pos}  ({pos/total*100:.1f}%)")
        print(f"Neutral  (1)    : {neu}  ({neu/total*100:.1f}%)")
        print(f"Negative (0)    : {neg}  ({neg/total*100:.1f}%)")

    # == PREPROCESSING ========================================================─
    # Each step is a named function so individual steps can be swapped/disabled.

    def _step_emoji_tag_injection(self, text):
        """Pre-step: scan emojis and collect sentiment tags before demojize."""
        tags = []
        if self.emoji_sentiment_map:
            for item in emoji.emoji_list(str(text)):
                char = item["emoji"]
                score = self.emoji_sentiment_map.get(char)
                # Fallback for emojis not in CSV
                if score is None and self.emoji_fallback is not None:
                    score = self.emoji_fallback.score_emoji(char)
                if score is not None:
                    if score > 0.3:
                        tags.append("emoji_strongly_positive")
                    elif score < -0.1:
                        tags.append("emoji_strongly_negative")
                    else:
                        tags.append("emoji_neutral_signal")
        return tags

    def _step_demojize(self, text):
        """Step 1: Convert emojis to descriptive text."""
        return emoji.demojize(str(text), delimiters=(" ", " ")).replace("_", " ").replace("-", " ")

    def _step_lowercase(self, text):
        """Step 2: Lowercase."""
        return text.lower()

    def _step_remove_urls(self, text):
        """Step 3: Remove URLs."""
        return re.sub(r'http\S+|www\S+', '', text)

    def _step_remove_mentions(self, text):
        """Step 4: Remove @mentions."""
        return re.sub(r'@\w+', '', text)

    def _step_remove_hashtags(self, text):
        """Step 5: Remove hashtags."""
        return re.sub(r'#\w+', '', text)

    def _step_remove_punctuation_digits(self, text):
        """Step 6: Remove punctuation and digits, preserving underscores."""
        punctuation_to_remove = string.punctuation.replace('_', '')
        text = text.translate(str.maketrans('', '', punctuation_to_remove))
        return re.sub(r'\d+', '', text)

    def _step_remove_stopwords(self, words):
        """Step 7: Remove stopwords."""
        return [w for w in words if w not in self.stop_words and len(w) > 1]

    def _step_lemmatize(self, words):
        """Step 8: Lemmatize."""
        return [self.lemmatizer.lemmatize(w) for w in words]

    def clean_text(self, text):
        """Emoji-aware 8-step cleaning pipeline with sentiment tag injection, optional hashtag parsing, slang normalization, and negation handling."""
        # Pre-step: emoji tag injection
        sentiment_tags = self._step_emoji_tag_injection(text)

        # Steps 1-6: text transformations
        text = self._step_demojize(text)
        
        # Optional Hashtag Parsing (runs before lowercasing to preserve camelCase info)
        if hasattr(self, "parse_hashtags") and self.parse_hashtags:
            text = self.hashtag_parser.parse_and_replace(text)

        text = self._step_lowercase(text)
        
        # Optional Slang Normalization (runs before negation handling to expand acronyms first)
        if hasattr(self, "slang_normalization") and self.slang_normalization:
            text = self.slang_normalizer.normalize(text)
        
        # Optional Negation Handling (runs before punctuation removal to use clause boundaries)
        if hasattr(self, "negation_handling") and self.negation_handling:
            text = self.negation_handler.handle_negation(text)

        text = self._step_remove_urls(text)
        text = self._step_remove_mentions(text)
        text = self._step_remove_hashtags(text)
        text = self._step_remove_punctuation_digits(text)

        # Steps 7-8: word-level transformations
        words = text.split()
        words = self._step_remove_stopwords(words)
        words = self._step_lemmatize(words)

        # Post-step: append emoji sentiment tags
        words.extend(sentiment_tags)
        return ' '.join(words)

    def preprocess(self):
        """Apply clean_text to the full dataset and split into train/test."""
        print("\nPreprocessing text (8-step emoji-aware pipeline)...")
        print("\nBefore -> After (first 3 rows):")
        for i in range(min(3, len(self.df))):
            before = self.df["text"].iloc[i]
            after  = self.clean_text(before)
            safe_before = str(before)[:90].encode('ascii', 'backslashreplace').decode('ascii')
            safe_after  = str(after)[:90].encode('ascii', 'backslashreplace').decode('ascii')
            print(f"  Before : {safe_before}")
            print(f"  After  : {safe_after}\n")

        self.df["clean_text"] = self.df["text"].apply(self.clean_text)
        X = self.df["clean_text"]
        y = self.df["sentiment"]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Train samples : {len(self.X_train)}")
        print(f"Test  samples : {len(self.X_test)}")

    # == FEATURE EXTRACTION ====================================================

    def vectorize(self):
        """Convert cleaned text to TF-IDF features, optionally with transformer embeddings."""
        print("\nApplying TF-IDF vectorization...")
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), max_features=75000, sublinear_tf=True, max_df=0.95
        )
        self.X_train_tfidf = self.vectorizer.fit_transform(self.X_train)
        self.X_test_tfidf  = self.vectorizer.transform(self.X_test)
        print(f"Vocabulary size  : {len(self.vectorizer.vocabulary_)}")
        print(f"TF-IDF train     : {self.X_train_tfidf.shape}")
        print(f"TF-IDF test      : {self.X_test_tfidf.shape}")

        # Optional: concatenate transformer embeddings
        if self.use_transformer and self.transformer_extractor is not None:
            print("\nGenerating transformer embeddings...")
            import scipy.sparse as sp
            train_texts = self.X_train.tolist()
            test_texts  = self.X_test.tolist()

            train_emb = self.transformer_extractor.transform(train_texts)
            test_emb  = self.transformer_extractor.transform(test_texts)

            # Convert to sparse and concatenate
            train_emb_sparse = sp.csr_matrix(train_emb)
            test_emb_sparse  = sp.csr_matrix(test_emb)

            self.X_train_tfidf = sp.hstack([self.X_train_tfidf, train_emb_sparse])
            self.X_test_tfidf  = sp.hstack([self.X_test_tfidf, test_emb_sparse])
            print(f"Combined train   : {self.X_train_tfidf.shape}")
            print(f"Combined test    : {self.X_test_tfidf.shape}")

        # Optional: concatenate emoji embeddings
        if self.use_emoji_embeddings:
            print("\nGenerating emoji embeddings...")
            import scipy.sparse as sp
            self._init_emoji_embedder()
            train_raw_texts = self.df.loc[self.X_train.index, "text"].tolist()
            test_raw_texts  = self.df.loc[self.X_test.index, "text"].tolist()

            train_emoji_emb = self.emoji_embedder.transform_batch(train_raw_texts)
            test_emoji_emb  = self.emoji_embedder.transform_batch(test_raw_texts)

            # Convert to sparse and concatenate
            train_emoji_sparse = sp.csr_matrix(train_emoji_emb)
            test_emoji_sparse  = sp.csr_matrix(test_emoji_emb)

            self.X_train_tfidf = sp.hstack([self.X_train_tfidf, train_emoji_sparse])
            self.X_test_tfidf  = sp.hstack([self.X_test_tfidf, test_emoji_sparse])
            print(f"Combined (with emoji) train: {self.X_train_tfidf.shape}")
            print(f"Combined (with emoji) test : {self.X_test_tfidf.shape}")

        # Optional: concatenate domain lexicon features (2 dims: pos_sum, neg_sum)
        if self.domain_name and self.domain_name != "default" and self.domain_adapter.word_overrides:
            print(f"\nGenerating domain lexicon features (domain={self.domain_name})...")
            import scipy.sparse as sp
            train_raw_texts = self.df.loc[self.X_train.index, "text"].tolist()
            test_raw_texts  = self.df.loc[self.X_test.index, "text"].tolist()

            train_domain_emb = self.domain_adapter.transform_batch(train_raw_texts)
            test_domain_emb  = self.domain_adapter.transform_batch(test_raw_texts)

            train_domain_sparse = sp.csr_matrix(train_domain_emb)
            test_domain_sparse  = sp.csr_matrix(test_domain_emb)

            self.X_train_tfidf = sp.hstack([self.X_train_tfidf, train_domain_sparse])
            self.X_test_tfidf  = sp.hstack([self.X_test_tfidf, test_domain_sparse])
            print(f"Combined (with domain) train: {self.X_train_tfidf.shape}")
            print(f"Combined (with domain) test : {self.X_test_tfidf.shape}")

        # Optional: SMOTE oversampling
        if self.use_smote:
            self._apply_smote()

    def _apply_smote(self):
        """Apply SMOTE to balance classes on the training TF-IDF matrix with config parameters."""
        self.logger.info("Applying class balancing oversampling...")
        from src.utils.config import get_config
        config = get_config()
        sampling_strategy = config.get("data.smote.sampling_strategy", "auto")
        k_neighbors = config.get("data.smote.k_neighbors", 5)

        # Check class counts to ensure we have enough samples for k_neighbors
        class_counts = pd.Series(self.y_train).value_counts()
        min_class_count = class_counts.min()
        
        if min_class_count <= k_neighbors:
            new_k = max(1, min_class_count - 1)
            self.logger.warning(
                f"Minimum class count ({min_class_count}) is less than or equal to k_neighbors ({k_neighbors}). "
                f"Reducing k_neighbors to {new_k}."
            )
            k_neighbors = new_k

        try:
            from imblearn.over_sampling import SMOTE
            # If min_class_count is 1, SMOTE cannot be run since k_neighbors must be >= 1. Fall back to RandomOverSampler.
            if min_class_count <= 1:
                self.logger.warning("Class count too small for SMOTE. Falling back to RandomOverSampler.")
                from imblearn.over_sampling import RandomOverSampler
                sampler = RandomOverSampler(random_state=42)
            else:
                sampler = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=k_neighbors, random_state=42)
                
            before_shape = self.X_train_tfidf.shape
            before_dist = class_counts.to_dict()

            self.X_train_tfidf, self.y_train = sampler.fit_resample(
                self.X_train_tfidf, self.y_train
            )
            
            # Clip negative values if any (efficiently for sparse matrix)
            if hasattr(self.X_train_tfidf, 'data'):
                self.X_train_tfidf.data = np.clip(self.X_train_tfidf.data, 0, None)
            else:
                self.X_train_tfidf[self.X_train_tfidf < 0] = 0

            after_dist = pd.Series(self.y_train).value_counts().to_dict()
            self.logger.info(f"Class balancing complete: {before_shape[0]} samples -> {self.X_train_tfidf.shape[0]} samples.")
            self.logger.info(f"Distribution before: {before_dist} -> after: {after_dist}")
        except ImportError:
            self.logger.warning("imbalanced-learn not installed. Skipping SMOTE.")


    # == MODEL ================================================================─

    def build_model(self):
        """Build Stacking Classifier with class_weight='balanced' and CalibratedSVM."""
        print("\nBuilding Stacking Classifier (3-class, balanced)...")
        from src.utils.config import get_config
        config = get_config()

        lr_c = config.get("model.logistic_regression.C", 1.0)
        lr_max_iter = config.get("model.logistic_regression.max_iter", 1000)
        lr_class_weight = config.get("model.logistic_regression.class_weight", "balanced")

        nb_alpha = config.get("model.multinomial_nb.alpha", 0.1)

        svc_c = config.get("model.linear_svc.C", 1.0)
        svc_max_iter = config.get("model.linear_svc.max_iter", 2000)
        svc_class_weight = config.get("model.linear_svc.class_weight", "balanced")

        stack_cv = config.get("model.stacking.cv", 5)
        stack_n_jobs = config.get("model.stacking.n_jobs", -1)
        stack_passthrough = config.get("model.stacking.passthrough", True)

        calibration_method = config.get("model.calibration.method", "sigmoid")
        calibration_cv = config.get("model.calibration.cv", 3)

        base_models = [
            ("logistic", LogisticRegression(
                max_iter=lr_max_iter, C=lr_c, class_weight=lr_class_weight
            )),
            ("naive_bayes", MultinomialNB(alpha=nb_alpha))
        ]

        # Wrap LinearSVC in CalibratedClassifierCV for predict_proba support
        base_svm = LinearSVC(C=svc_c, max_iter=svc_max_iter, class_weight=svc_class_weight)
        calibrated_svm = CalibratedClassifierCV(base_svm, method=calibration_method, cv=calibration_cv)

        self.model = StackingClassifier(
            estimators=base_models,
            final_estimator=calibrated_svm,
            passthrough=stack_passthrough, cv=stack_cv, n_jobs=stack_n_jobs
        )


        print("    Base models  : Logistic Regression (balanced) + Naive Bayes")
        print("    Meta-learner : CalibratedSVM (LinearSVC + CalibratedClassifierCV)")
        print("    Passthrough  : True  |  CV folds: 5")

    def train(self):
        """Fit the stacking classifier on training data."""
        print("\nTraining model (this may take a few minutes)...")
        self.model.fit(self.X_train_tfidf, self.y_train)
        print("Training complete.")


    # == EVALUATION ============================================================

    def evaluate(self):
        """Predict on test set and print accuracy + classification report."""
        print("\n" + "=" * 60)
        print("  MODEL EVALUATION (3-class)")
        print("=" * 60)
        self.predictions = self.model.predict(self.X_test_tfidf)
        accuracy = accuracy_score(self.y_test, self.predictions)
        print(f"\nAccuracy : {accuracy * 100:.2f}%")
        print("\nClassification Report:")
        print(classification_report(self.y_test, self.predictions,
                                    target_names=LABEL_NAMES))

        # Per-class recall check
        report_dict = classification_report(
            self.y_test, self.predictions,
            target_names=LABEL_NAMES, output_dict=True
        )
        neg_recall = report_dict["Negative"]["recall"]
        print(f"Negative class recall: {neg_recall:.4f}  "
              f"{'✓ meets target (≥0.78)' if neg_recall >= 0.78 else '✗ below target (0.78)'}")

        print("\nSample predictions (every 100th test item):")
        for i, (pred, actual) in enumerate(zip(self.predictions, self.y_test)):
            if i % 100 == 0:
                status = "✓" if pred == actual else "✗"
                p_lbl  = LABEL_NAMES[pred]
                a_lbl  = LABEL_NAMES[actual]
                print(f"  {status} [{p_lbl:8} | actual: {a_lbl:8}] {self.X_test.iloc[i][:65]}")

    def evaluate_enhanced(self):
        """Run enhanced evaluation: cross-validation, ROC-AUC, calibration, latency."""
        print("\n== Enhanced Evaluation ==")
        try:
            from evaluation import Evaluator
            evaluator = Evaluator(
                model=self.model,
                vectorizer=self.vectorizer,
                X_train=self.X_train_tfidf,
                y_train=self.y_train,
                X_test_tfidf=self.X_test_tfidf,
                y_test=self.y_test,
                target_names=LABEL_NAMES
            )
            evaluator.full_report()
        except Exception as e:
            print(f"  Enhanced evaluation failed: {e}")

    # == HYBRID PREDICTION ====================================================─

    def _compute_emoji_score(self, text):
        """
        Return average emoji sentiment score for text, or None if no emojis found.
        Uses CSV map first, falls back to VADER-based scoring for unknown emojis.
        """
        scores = []
        for item in emoji.emoji_list(str(text)):
            char = item["emoji"]
            score = self.emoji_sentiment_map.get(char)
            if score is None and self.emoji_fallback is not None:
                score = self.emoji_fallback.score_emoji(char)
            if score is not None:
                scores.append(score)
        return float(np.mean(scores)) if scores else None

    def _get_emoji_tags(self, text):
        """Return list of emoji tag dicts found in text."""
        tags = []
        for item in emoji.emoji_list(str(text)):
            char = item["emoji"]
            score = self.emoji_sentiment_map.get(char)
            source = "csv"
            if score is None and self.emoji_fallback is not None:
                score = self.emoji_fallback.score_emoji(char)
                source = "fallback"
            if score is not None:
                tags.append({"emoji": char, "score": round(score, 3), "source": source})
        return tags

    def predict(self, text):
        """
        Classify input using hybrid scoring (3-class).

        Flow:
          1. Sarcasm detection check
          2. ML scoring (3-class probabilities)
          3. Emoji scoring (CSV + fallback)
          4. Hybrid blend: if not sarcastic and emojis present,
             blend ML probability with emoji probability

        Returns dict with all prediction details.
        """
        if self.model is None or self.vectorizer is None:
            print("Model not trained. Call run() first.")
            return None

        # == Sarcasm detection ==
        sarcasm_detected = False
        sarcasm_prob = 0.0
        if self.sarcasm_detector is not None and self.sarcasm_detector.is_trained:
            sarcasm_result = self.sarcasm_detector.detect(text)
            sarcasm_detected = sarcasm_result["sarcasm_detected"]
            sarcasm_prob = sarcasm_result["sarcasm_probability"]

        # == ML scoring ==
        cleaned    = self.clean_text(text)
        vectorized = self.vectorizer.transform([cleaned])

        # Add transformer features if enabled
        if self.use_transformer and self.transformer_extractor is not None:
            import scipy.sparse as sp
            emb = self.transformer_extractor.transform([text])
            emb_sparse = sp.csr_matrix(emb)
            vectorized = sp.hstack([vectorized, emb_sparse])

        # Add emoji embedding features if enabled
        if self.use_emoji_embeddings:
            import scipy.sparse as sp
            self._init_emoji_embedder()
            emoji_emb = self.emoji_embedder.transform_batch([text])
            emoji_sparse = sp.csr_matrix(emoji_emb)
            vectorized = sp.hstack([vectorized, emoji_sparse])

        # Add domain lexicon features if enabled
        if self.domain_name and self.domain_name != "default" and self.domain_adapter.word_overrides:
            import scipy.sparse as sp
            domain_emb = self.domain_adapter.transform_batch([text])
            domain_sparse = sp.csr_matrix(domain_emb)
            vectorized = sp.hstack([vectorized, domain_sparse])

        # Get class probabilities from calibrated model
        ml_probs = self.model.predict_proba(vectorized)[0]  # [neg, neutral, pos]

        # == Emoji scoring ==
        emoji_score = self._compute_emoji_score(text)
        emoji_tags  = self._get_emoji_tags(text)

        # == Hybrid blending ==
        if emoji_score is not None and not sarcasm_detected:
            # Map emoji score (-1, +1) to 3-class probability
            # score > 0.3 -> positive, score < -0.1 -> negative, between -> neutral
            if emoji_score > 0.3:
                emoji_probs = np.array([0.05, 0.15, 0.80])
            elif emoji_score < -0.1:
                emoji_probs = np.array([0.80, 0.15, 0.05])
            else:
                emoji_probs = np.array([0.15, 0.70, 0.15])

            # Blend: 65% ML + 35% emoji
            final_probs = 0.65 * ml_probs + 0.35 * emoji_probs
            mode = "hybrid"
        else:
            final_probs = ml_probs
            mode = "ml_only"

        # Normalize probabilities
        final_probs = final_probs / final_probs.sum()

        # Determine class
        result_idx = int(np.argmax(final_probs))
        raw_label = LABEL_NAMES[result_idx]
        confidence = float(final_probs[result_idx])

        # Load thresholds from config
        from src.utils.config import get_config
        config = get_config()
        high_thresh = config.get("prediction.confidence.high_threshold", 0.75)
        med_thresh = config.get("prediction.confidence.medium_threshold", 0.50)
        reject_thresh = config.get("prediction.confidence.reject_threshold", 0.40)

        # Categorize confidence level
        if confidence >= high_thresh:
            confidence_level = "High"
        elif confidence >= med_thresh:
            confidence_level = "Medium"
        else:
            confidence_level = "Low"

        # Apply prediction rejection if confidence is below reject threshold
        is_rejected = confidence < reject_thresh
        label = "Ambiguous" if is_rejected else raw_label

        # Build result dict
        result = {
            "sentiment": label,
            "raw_sentiment": raw_label,
            "score": confidence,
            "confidence_level": confidence_level,
            "rejected": is_rejected,
            "probabilities": {
                "Negative": round(float(final_probs[0]), 4),
                "Neutral":  round(float(final_probs[1]), 4),
                "Positive": round(float(final_probs[2]), 4),
            },
            "mode": mode,
            "sarcasm_detected": sarcasm_detected,
            "sarcasm_probability": round(sarcasm_prob, 4),
            "emoji_tags": emoji_tags,
            "cleaned_text": cleaned,
        }


        # Print result
        safe_text = "".join(c if ord(c) < 128 else f"\\u{ord(c):04x}" for c in text)
        print(f"\n  Input       : {safe_text}")
        print(f"  Cleaned     : {cleaned[:80]}")
        print(f"  Sarcasm     : {'Yes' if sarcasm_detected else 'No'} (prob: {sarcasm_prob:.3f})")
        print(f"  Mode        : {mode}")
        print(f"  Probabilities: Pos={final_probs[2]:.3f}  Neu={final_probs[1]:.3f}  Neg={final_probs[0]:.3f}")
        print(f"  Result      : {label}")
        if emoji_tags:
            safe_tags = []
            for t in emoji_tags:
                safe_char = "".join(c if ord(c) < 128 else f"\\u{ord(c):04x}" for c in t["emoji"])
                safe_tags.append({"emoji": safe_char, "score": t["score"], "source": t["source"]})
            print(f"  Emoji tags  : {safe_tags}")


        return result

    # == VISUALIZATIONS ========================================================

    def plot_word_clouds(self):
        """Plot word clouds for Positive, Neutral, and Negative training classes."""
        try:
            from wordcloud import WordCloud
        except ImportError:
            print("  wordcloud not installed. Run: pip install wordcloud")
            return

        print("\nGenerating word clouds (3-class)...")
        pos_text = ' '.join(self.X_train[self.y_train == LABEL_POSITIVE].tolist())
        neu_text = ' '.join(self.X_train[self.y_train == LABEL_NEUTRAL].tolist())
        neg_text = ' '.join(self.X_train[self.y_train == LABEL_NEGATIVE].tolist())

        wc_kwargs = dict(width=700, height=350, background_color='white',
                         max_words=120, collocations=False)

        pos_wc = WordCloud(colormap='Greens', **wc_kwargs).generate(pos_text if pos_text.strip() else "no_data")
        neg_wc = WordCloud(colormap='Reds',   **wc_kwargs).generate(neg_text if neg_text.strip() else "no_data")
        neu_wc = WordCloud(colormap='Blues',   **wc_kwargs).generate(neu_text if neu_text.strip() else "no_data")

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
        ax1.imshow(pos_wc, interpolation='bilinear'); ax1.axis('off')
        ax1.set_title('Positive Sentiment', fontsize=14, fontweight='bold', color='green', pad=12)

        ax2.imshow(neu_wc, interpolation='bilinear'); ax2.axis('off')
        ax2.set_title('Neutral Sentiment', fontsize=14, fontweight='bold', color='steelblue', pad=12)

        ax3.imshow(neg_wc, interpolation='bilinear'); ax3.axis('off')
        ax3.set_title('Negative Sentiment', fontsize=14, fontweight='bold', color='red', pad=12)

        plt.suptitle('Word Clouds - Training Data per Sentiment Class (3-class)', fontsize=12)
        plt.tight_layout()
        plt.savefig('plot_word_clouds.png', dpi=150)
        plt.show()
        print('Saved: plot_word_clouds.png')

    def plot_confusion_matrix(self):
        """Display a 3×3 heatmap confusion matrix."""
        print("\nGenerating 3×3 confusion matrix...")
        if self.predictions is None:
            self.predictions = self.model.predict(self.X_test_tfidf)
        cm   = confusion_matrix(self.y_test, self.predictions)
        disp = ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES)
        fig, ax = plt.subplots(figsize=(8, 7))
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title("Confusion Matrix (3-class)\nStacking Classifier - LR + NB -> CalibratedSVM")
        plt.tight_layout()
        plt.savefig("plot_confusion_matrix.png", dpi=150)
        plt.show()
        print("Saved: plot_confusion_matrix.png")

    def plot_top_features(self, n=15):
        """Plot top SVM-weighted words for each class."""
        print("\nGenerating top features charts...")
        # With CalibratedClassifierCV, we need to access the base estimator's coefficients
        try:
            # CalibratedClassifierCV wraps calibrated classifiers
            final = self.model.final_estimator_
            if hasattr(final, 'calibrated_classifiers_'):
                # Average coefficients across calibrated classifiers
                coefs = []
                for cc in final.calibrated_classifiers_:
                    if hasattr(cc.estimator, 'coef_'):
                        coefs.append(cc.estimator.coef_)
                if coefs:
                    coef = np.mean(coefs, axis=0)
                else:
                    print("  Cannot extract feature weights from calibrated model.")
                    return
            elif hasattr(final, 'coef_'):
                coef = final.coef_
            else:
                print("  Cannot extract feature weights from this model type.")
                return
        except Exception as e:
            print(f"  Could not extract feature weights: {e}")
            return

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        n_total_features = coef.shape[1]
        n_vocab = len(feature_names)
        n_base_out = n_total_features - n_vocab

        # For multi-class, coef has shape (n_classes, n_features)
        if coef.ndim == 1:
            # Binary case fallback
            tfidf_coef = coef[n_base_out:]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
            top_pos_idx = np.argsort(tfidf_coef)[-n:]
            top_neg_idx = np.argsort(tfidf_coef)[:n]
            ax1.barh(feature_names[top_pos_idx], tfidf_coef[top_pos_idx], color='green', alpha=0.8)
            ax1.set_title(f'Top {n} Positive')
            ax2.barh(feature_names[top_neg_idx], tfidf_coef[top_neg_idx], color='red', alpha=0.8)
            ax2.set_title(f'Top {n} Negative')
        else:
            # Multi-class: show top features per class
            fig, axes = plt.subplots(1, 3, figsize=(20, 7))
            colors = ['red', 'steelblue', 'green']
            for cls_idx, (ax, color, name) in enumerate(zip(axes, colors, LABEL_NAMES)):
                cls_coef = coef[cls_idx, n_base_out:] if n_base_out < coef.shape[1] else coef[cls_idx]
                top_idx = np.argsort(cls_coef)[-n:]
                ax.barh(feature_names[top_idx], cls_coef[top_idx], color=color, alpha=0.8)
                ax.set_title(f'Top {n} {name} Features')
                ax.set_xlabel('Weight')

        plt.suptitle('What the Model Learned - Top Features per Class', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig('plot_top_features.png', dpi=150)
        plt.show()
        print('Saved: plot_top_features.png')

    # == SERIALIZATION ========================================================─

    def serialize_pipeline(self, path="model_pipeline.joblib"):
        """Serialize the full pipeline (model + vectorizer + modules) for API use."""
        print(f"\nSerializing pipeline to '{path}'...")
        bundle = {
            "vectorizer": self.vectorizer,
            "model": self.model,
            "emoji_sentiment_map": self.emoji_sentiment_map,
            "sarcasm_detector": self.sarcasm_detector,
            "emoji_fallback": self.emoji_fallback,
            "transformer_extractor": self.transformer_extractor,
            "use_transformer": self.use_transformer,
            "label_names": LABEL_NAMES,
            "stop_words": self.stop_words,
            "emoji_embedder": self.emoji_embedder,
            "use_emoji_embeddings": self.use_emoji_embeddings,
            "domain_adapter": self.domain_adapter,
            "domain_name": self.domain_name,
        }
        joblib.dump(bundle, path)
        print(f"  Saved: {path}")

    # == FULL PIPELINE ========================================================─

    def run(self, sentiment140_sample_size=50000):
        """Run the complete pipeline from data loading to evaluation and plots."""
        print("=" * 60)
        print("  SENTIMENT ANALYSIS v2.0 - FULL PIPELINE (3-class)")
        print("=" * 60)

        # Initialize auxiliary modules
        self._init_sarcasm_detector()
        self._init_emoji_fallback()
        self._init_transformer()

        # Main pipeline
        self.combine_datasets(sample_size=sentiment140_sample_size)
        self.preprocess()
        self.vectorize()
        self.build_model()
        self.train()
        self.evaluate()

        # Enhanced evaluation
        self.evaluate_enhanced()

        # Visualizations
        self.plot_word_clouds()
        self.plot_confusion_matrix()
        self.plot_top_features()

        # Serialize for API
        self.serialize_pipeline()

        print("\n" + "=" * 60)
        print("  PIPELINE COMPLETE")
        print("=" * 60)
        print("\nCall module.predict('your text here') to classify new sentences.")
        print("Run 'uvicorn api:app --reload' to start the inference API.")


if __name__ == "__main__":
    module = SentimentModule(
        sentiment140_path="dataSet/training.1600000.processed.noemoticon.csv",
        emoji_csv_path="dataSet/Emoji_Sentiment_Data_v1.0 (1).csv",
        emoji_tweets_path="dataSet/1k_data_emoji_tweets_senti_posneg.csv",
        use_smote=True,
        use_transformer=False  # Set True if sentence-transformers is installed
    )
    module.run()

    print("\n== Interactive Prediction (type 'quit' to exit) ==")
    while True:
        text = input("\nEnter a sentence: ").strip()
        if text.lower() in ("quit", "exit", "q"):
            break
        module.predict(text)
