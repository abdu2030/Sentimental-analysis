"""
Emoji Fallback Scoring Module
==============================

Provides an ``EmojiFallbackScorer`` that assigns sentiment scores to emojis
not covered by a pre-built CSV mapping.  It works by resolving the emoji's
Unicode name via the ``emoji`` library, then running that name through VADER
to obtain a compound sentiment score.

Usage:
    >>> scorer = EmojiFallbackScorer()
    >>> score = scorer.score_emoji("😍")
    >>> print(score)       # e.g. 0.6369
    >>> scorer.get_fallback_log()
    [{'emoji': '😍', 'name': 'smiling face with heart eyes', 'vader_score': 0.6369, 'timestamp': '...'}]
"""

from datetime import datetime

import emoji  # type: ignore[import-untyped]
import nltk  # type: ignore[import-untyped]
from nltk.sentiment.vader import SentimentIntensityAnalyzer  # type: ignore[import-untyped]


class EmojiFallbackScorer:
    """Score emojis not found in the primary CSV map via VADER on their Unicode name.

    For each emoji character the scorer:

    1. Converts it to a textual name using ``emoji.demojize()``
       (e.g. ``😍`` → ``:smiling_face_with_heart-eyes:``).
    2. Strips colons and replaces underscores/hyphens with spaces.
    3. Feeds the resulting phrase into VADER's
       ``SentimentIntensityAnalyzer`` and returns the compound score
       (range −1.0 to +1.0).

    Every call to :meth:`score_emoji` is recorded in an internal log that
    can be retrieved with :meth:`get_fallback_log` and cleared with
    :meth:`clear_log`.

    Attributes:
        sia (SentimentIntensityAnalyzer): Pre-initialised VADER analyser.

    Example:
        >>> scorer = EmojiFallbackScorer()
        >>> scorer.score_emoji("🔥")
        0.3612
    """

    def __init__(self) -> None:
        """Initialise the EmojiFallbackScorer.

        Downloads the VADER lexicon (silently) and creates the
        ``SentimentIntensityAnalyzer`` instance.
        """
        nltk.download("vader_lexicon", quiet=True)
        self.sia: SentimentIntensityAnalyzer = SentimentIntensityAnalyzer()
        self._log: list[dict[str, str | float]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_emoji(self, char: str) -> float:
        """Return a VADER-based sentiment score for a single emoji character.

        Args:
            char: A single emoji character (e.g. ``"😍"``).

        Returns:
            The VADER compound score for the emoji's Unicode name, in the
            range −1.0 to +1.0.  Returns ``0.0`` if *char* is not
            recognised as an emoji.
        """
        # Guard: non-emoji input → neutral score.
        if not emoji.is_emoji(char):
            return 0.0

        # Resolve textual name, e.g. ":smiling_face_with_heart-eyes:"
        raw_name: str = emoji.demojize(char)

        # Clean: strip colons, replace underscores and hyphens with spaces.
        cleaned_name: str = raw_name.strip(":").replace("_", " ").replace("-", " ")

        # Score via VADER.
        vader_scores: dict[str, float] = self.sia.polarity_scores(cleaned_name)
        compound: float = round(vader_scores["compound"], 4)

        # Log the fallback lookup.
        self._log.append(
            {
                "emoji": char,
                "name": cleaned_name,
                "vader_score": compound,
                "timestamp": datetime.now().isoformat(),
            }
        )

        return compound

    def get_fallback_log(self) -> list[dict[str, str | float]]:
        """Return the full fallback-scoring log.

        Returns:
            A list of dicts, each containing:

            * ``emoji`` – the original emoji character.
            * ``name`` – the cleaned Unicode name used for scoring.
            * ``vader_score`` – the VADER compound score.
            * ``timestamp`` – ISO-8601 timestamp of when the score was
              computed.
        """
        return list(self._log)

    def clear_log(self) -> None:
        """Clear the fallback-scoring log."""
        self._log.clear()

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"EmojiFallbackScorer(log_entries={len(self._log)})"
