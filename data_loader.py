"""
data_loader.py
==============

Unified data-loading module for the 3-class (Negative / Neutral / Positive)
sentiment analysis pipeline.  All six heterogeneous data sources are
normalised into a single schema:

    +-----------+-----------+
    | text      | sentiment |
    +-----------+-----------+
    | str       | int       |
    +-----------+-----------+

Where ``sentiment ∈ {0, 1, 2}`` maps to **Negative**, **Neutral**,
**Positive** respectively.

Supported sources
-----------------
1. Sentiment140  (local CSV, 1.6 M tweets, binary)
2. TweetEval – sentiment  (HuggingFace, 3-class)
3. Emoji tweets  (local CSV, 1 K rows, binary)
4. TweetEval – emoji  (HuggingFace, 20-class emoji → sentiment via map)
5. SST-2  (HuggingFace, binary)
6. Twitter Financial News Sentiment  (HuggingFace, 3-class)

Usage
-----
>>> from data_loader import DataLoader
>>> dl = DataLoader(
...     sentiment140_path="dataSet/training.1600000.processed.noemoticon.csv",
...     emoji_csv_path="dataSet/Emoji_Sentiment_Data_v1.0 (1).csv",
...     emoji_tweets_path="dataSet/1k_data_emoji_tweets_senti_posneg.csv",
...     emoji_sentiment_map=my_emoji_map,
... )
>>> df = dl.combine_all(sentiment140_sample_size=50_000)
"""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Label constants
# ---------------------------------------------------------------------------
NEGATIVE = 0
NEUTRAL = 1
POSITIVE = 2

_LABEL_NAMES = {NEGATIVE: "Negative", NEUTRAL: "Neutral", POSITIVE: "Positive"}


def _print_distribution(df: pd.DataFrame, source_name: str) -> None:
    """Pretty-print the class distribution of a loaded DataFrame."""
    total = len(df)
    counts = df["sentiment"].value_counts().sort_index()
    parts = []
    for label_id in sorted(_LABEL_NAMES.keys()):
        count = counts.get(label_id, 0)
        parts.append(f"{_LABEL_NAMES[label_id]}={count}")
    print(f"    Loaded {total:,} rows from {source_name}: {', '.join(parts)}")


class DataLoader:
    """Consolidates every dataset source used by the sentiment pipeline.

    Parameters
    ----------
    sentiment140_path : str
        Path to the Sentiment140 CSV
        (``training.1600000.processed.noemoticon.csv``).
    emoji_csv_path : str
        Path to the emoji-sentiment lexicon CSV
        (``Emoji_Sentiment_Data_v1.0 (1).csv``).
    emoji_tweets_path : str
        Path to the 1 K emoji-tweets CSV
        (``1k_data_emoji_tweets_senti_posneg.csv``).
    emoji_sentiment_map : dict
        Mapping ``{emoji_str: float_score}`` loaded externally from the
        emoji lexicon.  Scores > 0.5 → Positive, > 0.0 → Neutral, else
        row is dropped.
    """

    def __init__(
        self,
        sentiment140_path: Optional[str] = None,
        emoji_csv_path: Optional[str] = None,
        emoji_tweets_path: Optional[str] = None,
        emoji_sentiment_map: Optional[Dict[str, float]] = None,
    ) -> None:
        from src.utils.config import get_config
        config = get_config()
        self.sentiment140_path = sentiment140_path or config.get("paths.sentiment140_path")
        self.emoji_csv_path = emoji_csv_path or config.get("paths.emoji_lexicon_path")
        self.emoji_tweets_path = emoji_tweets_path or config.get("paths.emoji_tweets_path")
        self.emoji_sentiment_map = emoji_sentiment_map if emoji_sentiment_map is not None else {}


    # ==================================================================
    # 1. Sentiment140 (local CSV)
    # ==================================================================
    def load_sentiment140(self, sample_size: int = 50_000) -> pd.DataFrame:
        """Load balanced sample from the Sentiment140 dataset.

        The raw CSV uses ``0 = Negative`` and ``4 = Positive`` with no
        neutral class.  We map ``{0→0, 4→2}`` and sample *balanced*
        halves (equal positive / negative).

        Parameters
        ----------
        sample_size : int
            Total number of rows to return (half positive, half negative).

        Returns
        -------
        pd.DataFrame
            Columns ``["text", "sentiment"]``.

        Raises
        ------
        FileNotFoundError
            If *sentiment140_path* does not exist.
        """
        print(f"[1/6] Loading Sentiment140 from '{self.sentiment140_path}' ...")

        df = pd.read_csv(
            self.sentiment140_path,
            encoding="latin-1",
            header=None,
            names=["sentiment", "id", "date", "query", "user", "text"],
            usecols=["sentiment", "text"],
        )

        # Map original labels: 0→Negative(0), 4→Positive(2)
        df["sentiment"] = df["sentiment"].map({0: NEGATIVE, 4: POSITIVE})
        df.dropna(subset=["sentiment", "text"], inplace=True)
        df["sentiment"] = df["sentiment"].astype(int)

        # Balanced sampling
        half = sample_size // 2
        neg = df[df["sentiment"] == NEGATIVE]
        pos = df[df["sentiment"] == POSITIVE]

        neg_sample = neg.sample(n=min(half, len(neg)), random_state=42)
        pos_sample = pos.sample(n=min(half, len(pos)), random_state=42)

        result = pd.concat([neg_sample, pos_sample], ignore_index=True)
        result = result[["text", "sentiment"]]

        _print_distribution(result, "Sentiment140")
        return result

    # ==================================================================
    # 2. TweetEval – sentiment (HuggingFace)
    # ==================================================================
    def load_tweeteval(self) -> pd.DataFrame:
        """Load TweetEval sentiment task (3-class with neutrals).

        Downloads ``cardiffnlp/tweet_eval`` ``sentiment`` config from
        HuggingFace and combines train / validation / test splits.

        Label mapping (identity): ``{0→0, 1→1, 2→2}``
        (Negative, Neutral, Positive).

        Returns
        -------
        pd.DataFrame
            Columns ``["text", "sentiment"]``.
        """
        from datasets import load_dataset

        print("[2/6] Loading TweetEval sentiment from HuggingFace ...")

        dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")

        frames = []
        for split_name in ("train", "validation", "test"):
            if split_name in dataset:
                split = dataset[split_name]
                split_df = pd.DataFrame({"text": split["text"], "sentiment": split["label"]})
                frames.append(split_df)

        df = pd.concat(frames, ignore_index=True)

        # Labels are already 0=neg, 1=neutral, 2=pos — identity map
        df["sentiment"] = df["sentiment"].map({0: NEGATIVE, 1: NEUTRAL, 2: POSITIVE})
        df.dropna(subset=["sentiment", "text"], inplace=True)
        df["sentiment"] = df["sentiment"].astype(int)

        _print_distribution(df, "TweetEval-sentiment")
        return df

    # ==================================================================
    # 3. Emoji tweets (local CSV)
    # ==================================================================
    def load_emoji_tweets(self) -> pd.DataFrame:
        """Load ~1 K emoji-annotated tweets from local CSV.

        Expects string sentiment labels (``positive`` / ``negative``).
        Maps to ``{positive→2, negative→0}``.  No neutral class.

        Returns
        -------
        pd.DataFrame
            Columns ``["text", "sentiment"]``.

        Raises
        ------
        FileNotFoundError
            If *emoji_tweets_path* does not exist.
        """
        print(f"[3/6] Loading emoji tweets from '{self.emoji_tweets_path}' ...")

        df = pd.read_csv(self.emoji_tweets_path)

        # Normalise column names to lowercase for safety
        df.columns = [c.strip().lower() for c in df.columns]

        # Identify the text and sentiment columns (flexible matching)
        text_col = None
        sent_col = None
        for col in df.columns:
            if "text" in col or "tweet" in col:
                text_col = col
            if "sent" in col or "label" in col:
                sent_col = col

        if text_col is None or sent_col is None:
            # Fall back to positional columns
            text_col = df.columns[0]
            sent_col = df.columns[1]

        df = df.rename(columns={text_col: "text", sent_col: "sentiment"})

        # Map string labels → integers
        label_map = {"positive": POSITIVE, "negative": NEGATIVE}
        df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower().map(label_map)
        df.dropna(subset=["sentiment", "text"], inplace=True)
        df["sentiment"] = df["sentiment"].astype(int)

        result = df[["text", "sentiment"]].copy()

        _print_distribution(result, "Emoji Tweets")
        return result

    # ==================================================================
    # 4. TweetEval – emoji (HuggingFace + emoji_sentiment_map)
    # ==================================================================
    def load_tweeteval_emoji(self) -> pd.DataFrame:
        """Load TweetEval emoji task and infer sentiment from emoji labels.

        The emoji task has 20 classes (one per emoji).  We convert each
        class to its emoji character, look up the sentiment score in
        :attr:`emoji_sentiment_map`, and bin:

        * ``score > 0.5`` → Positive (2)
        * ``score > 0.0`` → Neutral (1)
        * otherwise → **drop** the row

        Returns
        -------
        pd.DataFrame
            Columns ``["text", "sentiment"]``.
        """
        from datasets import load_dataset

        print("[4/6] Loading TweetEval emoji from HuggingFace ...")

        label_to_emoji = {
            0: "❤", 1: "😍", 2: "😂", 3: "💕", 4: "🔥",
            5: "😊", 6: "😎", 7: "✨", 8: "💙", 9: "😘",
            10: "📷", 11: "🇺🇸", 12: "☀", 13: "💜", 14: "😉",
            15: "💯", 16: "😁", 17: "🎄", 18: "📸", 19: "😜",
        }

        dataset = load_dataset("cardiffnlp/tweet_eval", "emoji")

        frames = []
        for split_name in ("train", "validation", "test"):
            if split_name in dataset:
                split = dataset[split_name]
                split_df = pd.DataFrame({"text": split["text"], "label": split["label"]})
                frames.append(split_df)

        df = pd.concat(frames, ignore_index=True)

        # Map numeric label → emoji → sentiment score → 3-class label
        def _label_from_emoji(label_id: int) -> Optional[int]:
            emoji_char = label_to_emoji.get(label_id)
            if emoji_char is None:
                return None
            score = self.emoji_sentiment_map.get(emoji_char)
            if score is None:
                return None
            if score > 0.5:
                return POSITIVE
            elif score > 0.0:
                return NEUTRAL
            else:
                return None  # drop negative / ambiguous

        df["sentiment"] = df["label"].apply(_label_from_emoji)
        df.dropna(subset=["sentiment", "text"], inplace=True)
        df["sentiment"] = df["sentiment"].astype(int)

        result = df[["text", "sentiment"]].copy()

        _print_distribution(result, "TweetEval-emoji")
        return result

    # ==================================================================
    # 5. SST-2 (HuggingFace)
    # ==================================================================
    def load_sst2(self) -> pd.DataFrame:
        """Load Stanford Sentiment Treebank v2 (binary) from HuggingFace.

        Uses **only the train split** because the official test set has
        no labels (``label == -1``).

        Label mapping: ``{0→0 (Negative), 1→2 (Positive)}``.

        Returns
        -------
        pd.DataFrame
            Columns ``["text", "sentiment"]``.
        """
        from datasets import load_dataset

        print("[5/6] Loading SST-2 from HuggingFace ...")

        dataset = load_dataset("stanfordnlp/sst2", split="train")

        df = pd.DataFrame({
            "text": dataset["sentence"],
            "sentiment": dataset["label"],
        })

        # Binary → 3-class (no neutral): 0→Negative, 1→Positive
        df["sentiment"] = df["sentiment"].map({0: NEGATIVE, 1: POSITIVE})
        df.dropna(subset=["sentiment", "text"], inplace=True)
        df["sentiment"] = df["sentiment"].astype(int)

        _print_distribution(df, "SST-2")
        return df

    # ==================================================================
    # 6. Twitter Financial News Sentiment (HuggingFace)
    # ==================================================================
    def load_twitter_financial(self) -> pd.DataFrame:
        """Load Twitter Financial News Sentiment dataset.

        Source: ``zeroshot/twitter-financial-news-sentiment`` on
        HuggingFace.

        The dataset labels may be integers or strings depending on the
        version.  We handle both cases:

        * **int**  : ``{0→0 (Bearish/Neg), 1→1 (Neutral), 2→2 (Bullish/Pos)}``
        * **str**  : ``{"Bearish"→0, "Neutral"→1, "Bullish"→2}``

        Returns
        -------
        pd.DataFrame
            Columns ``["text", "sentiment"]``.
        """
        from datasets import load_dataset

        print("[6/6] Loading Twitter Financial News Sentiment from HuggingFace ...")

        dataset = load_dataset("zeroshot/twitter-financial-news-sentiment")

        frames = []
        for split_name in dataset.keys():
            split = dataset[split_name]
            split_df = pd.DataFrame({"text": split["text"], "label": split["label"]})
            frames.append(split_df)

        df = pd.concat(frames, ignore_index=True)

        # Detect label type
        sample_label = df["label"].dropna().iloc[0] if len(df) > 0 else 0

        if isinstance(sample_label, str):
            str_map = {
                "Bearish": NEGATIVE,
                "bearish": NEGATIVE,
                "Neutral": NEUTRAL,
                "neutral": NEUTRAL,
                "Bullish": POSITIVE,
                "bullish": POSITIVE,
            }
            df["sentiment"] = df["label"].map(str_map)
        else:
            # Integer labels: 0=Bearish, 1=Neutral, 2=Bullish
            df["sentiment"] = df["label"].map({0: NEGATIVE, 1: NEUTRAL, 2: POSITIVE})

        df.dropna(subset=["sentiment", "text"], inplace=True)
        df["sentiment"] = df["sentiment"].astype(int)
        df = df[["text", "sentiment"]].copy()

        _print_distribution(df, "Twitter Financial News Sentiment")
        return df

    # ==================================================================
    # Combine all sources
    # ==================================================================
    def combine_all(self, sentiment140_sample_size: int = 50_000) -> pd.DataFrame:
        """Load and concatenate all six data sources.

        Each individual loader is wrapped in a ``try / except`` block so
        that a single failed download or missing file does **not** crash
        the entire pipeline — a warning is printed instead and the
        remaining sources are still used.

        Parameters
        ----------
        sentiment140_sample_size : int
            Sample size forwarded to :meth:`load_sentiment140`.

        Returns
        -------
        pd.DataFrame
            Shuffled, index-reset DataFrame with columns
            ``["text", "sentiment"]``.
        """
        print("=" * 60)
        print("  LOADING ALL DATASETS")
        print("=" * 60)

        loaders = [
            ("Sentiment140", lambda: self.load_sentiment140(sample_size=sentiment140_sample_size)),
            ("TweetEval-sentiment", self.load_tweeteval),
            ("Emoji Tweets", self.load_emoji_tweets),
            ("TweetEval-emoji", self.load_tweeteval_emoji),
            ("SST-2", self.load_sst2),
            ("Twitter Financial", self.load_twitter_financial),
        ]

        frames: list[pd.DataFrame] = []

        for name, loader_fn in loaders:
            try:
                df = loader_fn()
                frames.append(df)
            except FileNotFoundError as e:
                print(f"  [SKIP] {name}: file not found — {e}")
            except Exception as e:
                print(f"  [SKIP] {name}: failed — {type(e).__name__}: {e}")

        if not frames:
            print("[WARNING] No datasets were loaded successfully!")
            return pd.DataFrame(columns=["text", "sentiment"])

        combined = pd.concat(frames, ignore_index=True)

        # Shuffle deterministically
        combined = combined.sample(frac=1.0, random_state=42).reset_index(drop=True)

        # Print summary
        print("=" * 60)
        print(f"  COMBINED DATASET: {len(combined):,} total rows")
        counts = combined["sentiment"].value_counts().sort_index()
        for label_id in sorted(_LABEL_NAMES.keys()):
            count = counts.get(label_id, 0)
            pct = 100.0 * count / len(combined) if len(combined) else 0
            print(f"    {_LABEL_NAMES[label_id]:>8} (label {label_id}): {count:>8,}  ({pct:5.1f}%)")
        print("=" * 60)

        return combined
