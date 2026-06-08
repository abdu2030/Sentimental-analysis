# How the Sentiment Analysis Pipeline Works
### A plain-language walkthrough from raw text to final prediction

---

## Overview

The pipeline has two main phases:

1. **Training Phase** — loads data, cleans it, converts it to numbers, trains the model
2. **Prediction Phase** — takes a new sentence, processes it the same way, and uses both the trained model and a direct emoji lookup to produce a final answer

The diagram below shows the full flow:

```
┌─────────────────────────────────────────────────────────┐
│                     TRAINING PHASE                      │
│                                                         │
│  4 Datasets ──► Combine & Shuffle ──► Preprocessing    │
│                                            │            │
│                                       TF-IDF           │
│                                            │            │
│                                  Stacking Classifier   │
│                               (LR + NB → LinearSVM)   │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                    PREDICTION PHASE                     │
│                                                         │
│  New Sentence ──► Preprocessing ──► TF-IDF ──► ML     │
│        │                                        │       │
│        └──► Emoji CSV Lookup ──────────────────►│       │
│                                                 │       │
│                         Hybrid Score (65/35) ──►│       │
│                                                 ▼       │
│                                    Positive / Negative  │
└─────────────────────────────────────────────────────────┘
```

---

## Step 0 — Before Anything Runs: Loading the Emoji Sentiment Map

Before any training or prediction happens, the pipeline loads a special lookup table from the **Emoji Sentiment Ranking CSV** file. This file was built by showing thousands of tweets containing emojis to human raters, who judged each one as Positive, Neutral, or Negative.

The CSV has rows like this:

| Emoji | Occurrences | Negative | Neutral | Positive |
|---|---|---|---|---|
| 😍 | 8087 | 265 | 604 | 7218 |
| 😡 | 1462 | 1045 | 311 | 106 |
| 😂 | 14622 | 1246 | 4054 | 9322 |

For each emoji, the pipeline computes a single **sentiment score** using this formula:

```
score = (Positive − Negative) / (Positive + Neutral + Negative)
```

**Why merge Neutral into the denominator instead of ignoring it?**
Because Neutral responses dilute the signal. An emoji rated 50 Positive / 50 Negative / 900 Neutral is far less reliably positive than one rated 50 Positive / 50 Negative / 0 Neutral. Including Neutral in the total naturally penalises ambiguous emojis, pushing their score toward 0.

**Examples:**

| Emoji | Calculation | Score | Meaning |
|---|---|---|---|
| 😍 | (7218 − 265) / 8087 | **+0.61** | Strongly positive |
| 😡 | (106 − 1045) / 1462 | **−0.37** | Strongly negative |
| 😂 | (9322 − 1246) / 14622 | **+0.55** | Moderately positive (often sarcastic) |
| 😐 | (400 − 350) / 2000 | **+0.025** | Nearly neutral |

The result is stored in a dictionary:
```python
emoji_sentiment_map = {
    "😍": 0.61,
    "😡": -0.37,
    "😂": 0.55,
    ...514 emojis total...
}
```

**Filtering:** Emojis with fewer than 10 total occurrences in the dataset are dropped — too few rater judgements to be statistically meaningful. Non-emoji Unicode characters (arrows, box drawings, symbols) are also filtered out.

This map is used in **two different places** later: during preprocessing (tag injection) and during hybrid prediction (direct score blending).

---

## Step 1 — Loading and Combining the Four Datasets

The model is trained on data from four separate sources. Each source is loaded, standardized to two columns (`text`, `sentiment`), and then all four are merged into one big table.

---

### Source 1 — Sentiment140 (50,000 tweets)

**What it is:** 1.6 million tweets from 2009, labeled automatically using emoticons.
Tweets with `:)` → Positive. Tweets with `:(` → Negative.

**What we do:** Sample exactly 25,000 positive and 25,000 negative tweets (perfectly balanced). Remap original labels (0 and 4) to (0 and 1).

**Why:** Provides large-scale, balanced, word-based sentiment signal. The backbone of the training data.

---

### Source 2 — TweetEval Sentiment (~32,420 tweets)

**What it is:** A benchmark dataset of tweets labeled by human annotators as Negative (0), Neutral (1), or Positive (2).

**What we do:** Drop all Neutral rows. Keep only Positive (remapped to 1) and Negative (remapped to 0). Concatenate all three dataset splits (train, validation, test).

**Why:** Adds linguistic variety. Human-annotated labels are higher quality than emoticon-based automatic labeling.

---

### Source 3 — 1K Labeled Emoji Tweets (~1,000 tweets)

**What it is:** 1,000 tweets that were specifically collected because they contain emojis. Each one was manually labeled as Positive or Negative.

**What we do:** Load the CSV (columns: sentiment, post). Map string labels (`"positive"` → 1, `"negative"` → 0).

**Why:** This is the most important source for emoji handling. Without labeled examples of emoji-containing text, the model has no real training signal to learn that `emoji_strongly_positive` means positive. This dataset bridges that gap.

---

### Source 4 — TweetEval Emoji (mapped, Positive only)

**What it is:** A dataset of tweets labeled by which of 20 popular emojis they originally contained (❤, 😍, 😂, 💕, 🔥, etc.).

**What we do:**
1. For each tweet's label (0–19), look up the corresponding emoji in `label_to_emoji`
2. Look up that emoji's score in `emoji_sentiment_map`
3. If the score is **above 0.5** → label the tweet as Positive (1)
4. If the score is 0.5 or below → drop the tweet

**Example:**
```
Tweet label: 1  →  Emoji: 😍  →  CSV score: 0.61  →  0.61 > 0.5  →  Positive ✓
Tweet label: 2  →  Emoji: 😂  →  CSV score: 0.55  →  0.55 > 0.5  →  Positive ✓
Tweet label: 9  →  Emoji: 😘  →  CSV score: 0.48  →  0.48 < 0.5  →  Dropped ✗
```

**Why only Positive?** All 20 emoji classes in TweetEval are positive or ambiguous. None are clearly negative. This is a documented limitation — the dataset reinforces positive emoji signal but contributes no Negative examples.

---

### Combining

All four sources are concatenated into one table and shuffled randomly:

```
Sentiment140         50,000 rows
TweetEval sentiment ~32,420 rows
1K Emoji Tweets     ~1,000 rows
TweetEval emoji     variable rows (positive only)
──────────────────────────────
Total               ~83,000+ rows  (shuffled)
```

---

## Step 2 — Preprocessing (What Happens to Every Tweet)

Every tweet in the combined dataset is passed through the same cleaning pipeline before training. The same pipeline also runs on every new input sentence at prediction time.

Let's trace what happens to this example tweet:

> **Input:** `"Just got promoted today 🎉🎊 SO happy right now!! @myBoss #blessed https://t.co/abc123"`

---

### Pre-Step — Emoji Tag Injection (runs BEFORE any cleaning)

Before touching the text at all, the pipeline scans for emojis using `emoji.emoji_list()`, which finds each emoji and its position. For each emoji found, it looks up the score in `emoji_sentiment_map`.

```
🎉  →  score = 0.48  →  0.48 > 0.3  →  collect "emoji_strongly_positive"
🎊  →  score = 0.45  →  0.45 > 0.3  →  collect "emoji_strongly_positive"
```

Tags collected: `["emoji_strongly_positive", "emoji_strongly_positive"]`

**Why must this happen first?** Because the next step (Step 1) converts emoji characters into text words. After that conversion, the original emoji characters like 🎉 no longer exist in the string — they become the word `"party_popper"`. The lookup table uses the emoji character as the key, so the lookup must happen before they are converted.

**The tag thresholds:**
- Score > **+0.3** → `emoji_strongly_positive` (clearly positive emoji)
- Score < **−0.1** → `emoji_strongly_negative` (clearly negative emoji)
- Between −0.1 and +0.3 → no tag (ambiguous, e.g. 😂 at +0.22 — could be sarcasm)

The threshold of −0.1 rather than 0 for negative is intentional: it avoids tagging mildly ambiguous emojis as negative.

---

**Step 1 — Emoji Conversion (demojize)**

Every emoji is replaced with its official Unicode description, wrapped in spaces:

```
"Just got promoted today 🎉🎊 SO happy right now!! @myBoss #blessed https://t.co/abc123"
→ "Just got promoted today  party_popper   confetti_ball  SO happy right now!! @myBoss #blessed https://t.co/abc123"
```

---

**Step 2 — Lowercase**
```
→ "just got promoted today  party_popper   confetti_ball  so happy right now!! @myboss #blessed https://t.co/abc123"
```

---

**Step 3 — Remove URLs**
```
→ "just got promoted today  party_popper   confetti_ball  so happy right now!! @myboss #blessed "
```

---

**Step 4 — Remove @mentions**
```
→ "just got promoted today  party_popper   confetti_ball  so happy right now!!  #blessed "
```

---

**Step 5 — Remove hashtags**
```
→ "just got promoted today  party_popper   confetti_ball  so happy right now!!  "
```

---

**Step 6 — Remove punctuation and digits**
```
→ "just got promoted today  party popper   confetti ball  so happy right now   "
```

---

**Step 7 — Remove stopwords**

Common words with no sentiment value are removed (the, is, in, so, got, etc.):
```
→ ["promoted", "today", "party", "popper", "confetti", "ball", "happy", "right"]
```

---

**Step 8 — Lemmatize**

Each word is reduced to its base dictionary form:
```
"promoted" → "promote"
"party"    → "party"
"happy"    → "happy"
(all others unchanged in this example)
```
```
→ ["promote", "today", "party", "popper", "confetti", "ball", "happy", "right"]
```

---

**Post-Step — Append collected emoji tags**

The tags that were collected in the Pre-Step are now appended to the end of the word list:
```
→ ["promote", "today", "party", "popper", "confetti", "ball", "happy", "right",
   "emoji_strongly_positive", "emoji_strongly_positive"]
```

Final cleaned text (joined back to a string):
```
"promote today party popper confetti ball happy right emoji_strongly_positive emoji_strongly_positive"
```

**Compare this to what a standard pipeline would produce** (no emoji handling):
```
"promote today happy right"
```

The emoji-aware version has 2.5× more information and directly encodes the emotional content of the emojis.

---

## Step 3 — TF-IDF Vectorization

Once all ~83,000 tweets are cleaned, TF-IDF converts the text into numbers. Each tweet becomes a row of 50,000 numbers, where each number represents how important a specific word or bigram is to that tweet compared to all other tweets.

The word `emoji_strongly_positive` appears in many positive-labeled tweets (because it was injected there by the pre-step) and rarely in negative ones. So it gets a high TF-IDF weight in positive tweets and near-zero in negative ones. That is exactly the signal the model needs.

The vectorizer is configured with:
- **unigrams + bigrams** (single words and pairs like "not good", "very happy")
- **max 50,000 features** (the 50,000 most informative terms across the corpus)
- **sublinear TF scaling** (dampens the effect of a word appearing 100 times vs 10 times)

---

## Step 4 — Training the Stacking Classifier

The stacking classifier has two layers:

### Base Layer (runs first, in parallel)

Both base models see the same TF-IDF matrix and produce their own probability estimates:

- **Logistic Regression** — learns a linear weight for each of the 50,000 features
- **Naive Bayes** — computes word-by-word probability based on frequency per class

Their outputs are two probability scores per tweet (one from each model).

To prevent leaking, the base models are trained using **5-fold cross-validation**: the data is split into 5 groups, and each group's predictions are generated by a model trained on the other 4 groups. This is how the meta-learner gets predictions on data the base models never saw during their own training.

### Meta Layer (runs after)

The **Linear SVM** receives:
- The TF-IDF features (50,000 values) — because `passthrough=True`
- The Logistic Regression probability output
- The Naive Bayes probability output

So the SVM sees everything and makes the final decision. It can learn to trust LR more on some inputs and NB more on others, and it still has direct access to the full vocabulary.

---

## Step 5 — Prediction on a New Sentence (Hybrid Mode)

When you type a sentence in the GUI, the following happens:

**Example input:** `"This is the worst service ever 😡😭"`

---

### Path A — ML Scoring

1. The sentence is cleaned through the same preprocessing pipeline:

   Pre-Step:
   ```
   😡 → score = -0.37 → below -0.1 → collect "emoji_strongly_negative"
   😭 → score = -0.14 → below -0.1 → collect "emoji_strongly_negative"
   ```

   After all steps:
   ```
   "worst service ever enraged face loudly crying face emoji_strongly_negative emoji_strongly_negative"
   ```

2. TF-IDF vectorizes the cleaned text

3. The Stacking Classifier runs. The SVM produces a raw **decision score** (a signed number, e.g. −2.1 for very negative or +3.4 for very positive)

4. The raw score is passed through a **sigmoid function** to convert it into a probability between 0 and 1:

   ```
   ml_prob = 1 / (1 + e^(−raw_score))
   ```

   For a raw score of −2.1:
   ```
   ml_prob = 1 / (1 + e^2.1) = 1 / (1 + 8.17) = 0.109
   ```
   → ML says: **10.9% chance of positive** (very negative)

---

### Path B — Emoji CSV Scoring

Separately, the pipeline scans the **original raw text** (before any cleaning) for emojis:

```
😡 → CSV score = -0.37
😭 → CSV score = -0.14

Average raw score = (-0.37 + -0.14) / 2 = -0.255
```

This raw score is in the range (−1, +1). It is normalized to (0, 1):

```
emoji_prob = (raw_score + 1) / 2
emoji_prob = (-0.255 + 1) / 2 = 0.745 / 2 = 0.373
```
→ Emoji CSV says: **37.3% chance of positive** (negative emojis)

---

### Final Hybrid Score

Both scores are blended:

```
final_score = 0.65 × ml_prob + 0.35 × emoji_prob
final_score = 0.65 × 0.109  + 0.35 × 0.373
final_score = 0.071 + 0.131
final_score = 0.202
```

**0.202 < 0.5 → Result: Negative 😞**

**Why 65/35 split?** The ML model is the primary decision-maker because it was trained on thousands of examples and understands full sentence context. The emoji score provides a direct, reliable signal for the emojis specifically — a 35% weight is strong enough to meaningfully influence the result but not so strong that it can override a confident textual prediction.

---

### When there are no emojis

If the input has no emojis, the emoji CSV lookup returns nothing and the hybrid mode is skipped entirely. The ML probability is used directly:

```
final_score = ml_prob
```

The GUI will display `[ML only]` in the score line.

---

## Full Summary — One Sentence Through the Entire Pipeline

```
"This is the worst service ever 😡😭"
        │
        ├─► PRE-STEP: scan emojis
        │     😡 → -0.37 → tag: emoji_strongly_negative
        │     😭 → -0.14 → tag: emoji_strongly_negative
        │
        ├─► STEPS 1-8: clean text
        │     → "worst service ever enraged face loudly cry face"
        │
        ├─► POST-STEP: append tags
        │     → "worst service ever enraged face loudly cry face
        │        emoji_strongly_negative emoji_strongly_negative"
        │
        ├─► TF-IDF: convert to 50,000 numbers
        │
        ├─► STACKING CLASSIFIER:
        │     LR  → low positive probability
        │     NB  → low positive probability
        │     SVM → raw score: -2.1 → sigmoid → ml_prob: 0.109
        │
        ├─► EMOJI CSV:
        │     avg raw score: -0.255 → normalized → emoji_prob: 0.373
        │
        └─► HYBRID:
              0.65 × 0.109 + 0.35 × 0.373 = 0.202
              0.202 < 0.5 → NEGATIVE 😞
```
