# Emoji-Aware Sentiment Analysis Pipeline

A machine learning pipeline for classifying the sentiment of tweets and social media text as **Positive** or **Negative**. The system uses emoji-aware preprocessing, a multi-source training dataset, a Stacking Classifier ensemble, and a Hybrid Prediction Engine that directly incorporates emoji sentiment scores at inference time.

---

## Project Structure

```
Sentiment Model/
│
├── sentiment_gui.py                     ← Launch this to open the GUI
├── sentiment_analysis_model.py          ← Core pipeline (training + prediction)
│
├── dataSet/
│   ├── training.1600000.processed.noemoticon.csv   ← Sentiment140 (required)
│   ├── Emoji_Sentiment_Data_v1.0 (1).csv           ← Emoji Sentiment Ranking (required)
│   └── 1k_data_emoji_tweets_senti_posneg.csv       ← 1K Emoji Tweets (required)
│
├── requirements.txt                     ← Python package dependencies
│
├── README.md                            ← This file
├── pipeline_walkthrough.md              ← Plain-language explanation of the pipeline
├── testing_inputs.md                    ← Sample sentences to test the model
├── Classification_algorithms_explained.md ← Background on the algorithms used
└── TFIDF_explained.md                   ← Background on TF-IDF feature extraction
```

> **Note:** The TweetEval sentiment and emoji datasets are downloaded automatically from HuggingFace during training. An internet connection is required the first time you train.

---

## Requirements

- **Python 3.10 or higher** (developed and tested on Python 3.12)
- The packages listed in `requirements.txt`

---

## Setup — Step by Step

### 1. Make sure Python is installed

Open a terminal and check:

```bash
python --version
```

If Python is not installed, download it from https://www.python.org/downloads/

---

### 2. (Recommended) Create a virtual environment

This keeps the project's packages separate from your system Python:

```bash
# Create the environment
python -m venv venv

# Activate it — Windows
venv\Scripts\activate

# Activate it — Mac / Linux
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt.

---

### 3. Install all required packages

With your environment activated, run:

```bash
pip install -r requirements.txt
```

This installs everything in one step. It may take a few minutes the first time.

---

### 4. Download NLTK data (one-time, automatic)

The model downloads two small NLTK datasets the first time it runs (stopwords and WordNet). This happens automatically — no action needed. If you are offline, run this once while connected:

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

---

## Running the Project

### Option A — Graphical Interface (recommended)

```bash
python sentiment_gui.py
```

This opens the GUI. Steps inside the GUI:

1. Click **Train Model** — training takes approximately 5–10 minutes depending on your machine
2. Once training is complete, a notification will appear at the bottom
3. Use the **Predict** tab to type any sentence and classify it
4. Use the chart tabs (**Word Clouds**, **Confusion Matrix**, **Top Features**, **Emoji Features**) to explore what the model learned

---

### Option B — Command Line (script only)

```bash
python sentiment_analysis_model.py
```

This runs the full pipeline (data loading → preprocessing → training → evaluation → plots) and then opens an interactive prediction loop in the terminal.

---

## How the Model Works (Quick Summary)

The pipeline has two phases:

**Training:**

1. Loads and merges 4 datasets (~133,000+ tweets total)
2. Cleans each tweet with an emoji-aware pipeline (pre-step tag injection → 8 cleaning steps → post-step tag append)
3. Converts text to TF-IDF numerical features
4. Trains a Stacking Classifier: Logistic Regression + Naive Bayes (base) → Linear SVM (meta-learner)

**Prediction:**

- If the input contains **no emojis** → ML model score is used directly
- If the input contains **emojis** → hybrid score: `0.65 × ML_score + 0.35 × Emoji_CSV_score`

For a full detailed explanation with examples and calculations, read **`pipeline_walkthrough.md`**.

---

## Training Data Sources

| Dataset                     | Size                   | How it is used                                         |
| --------------------------- | ---------------------- | ------------------------------------------------------ |
| Sentiment140                | 100,000 rows (sampled) | Word-based signal, scale and balance                   |
| TweetEval Sentiment         | ~32,420 rows           | Linguistic variety, human-annotated                    |
| 1K Emoji Tweets             | ~1,000 rows            | Emoji signal, balanced pos/neg                         |
| TweetEval Emoji (mapped)    | variable               | Positive emoji reinforcement                           |
| Emoji Sentiment Ranking CSV | 514 emojis             | Tag injection + hybrid scoring (not training directly) |

---

## Troubleshooting

| Problem                                                | Solution                                                                      |
| ------------------------------------------------------ | ----------------------------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'customtkinter'` | Run `pip install -r requirements.txt` again                                   |
| `FileNotFoundError: dataSet/training...`               | Make sure the `dataSet` folder is in the same directory as the Python files   |
| HuggingFace download fails during training             | Check your internet connection; TweetEval is downloaded automatically         |
| Training is very slow                                  | Normal — the stacking classifier with 5-fold CV on 133K samples takes 10–20 min |
| GUI appears blank after training                       | Click on a different tab and back; the canvas refreshes on tab switch         |

---

## Reading Order

If you are new to this project, read the files in this order:

1. `README.md` — you are here
2. `pipeline_walkthrough.md` — understand the full pipeline with examples
3. `Classification_algorithms_explained.md` — understand why LR, NB, SVM were chosen
4. `TFIDF_explained.md` — understand how text becomes numbers
5. `testing_inputs.md` — sentences you can use to test the model yourself
