# Sentiment Analysis — Production NLP System

> A university sentiment-analysis project transformed into a full **production-grade NLP pipeline**: REST API, real-time monitoring, drift detection, auto-retraining, an interactive Streamlit dashboard, and a CI/CD pipeline — all in 30 commits.

[![CI](https://github.com/abdu2030/Sentimental-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/abdu2030/Sentimental-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![Tests](https://img.shields.io/badge/tests-136%20passed-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## ✨ Key Features

| Feature | Details |
|---------|---------|
| **3-class sentiment** | Positive / Neutral / Negative |
| **8-step NLP pipeline** | Negation handling, emoji embeddings, slang normalization, hashtag extraction, domain adaptation |
| **Stacking Classifier** | Logistic Regression + Naive Bayes → CalibratedSVM meta-learner |
| **Transformer support** | Optional `all-MiniLM-L6-v2` embeddings (384-dim) via HuggingFace |
| **FastAPI REST API** | `/predict`, `/batch`, `/explain`, `/health`, analytics & drift endpoints |
| **Streamlit Dashboard** | 8 interactive tabs: predict, batch, analytics, drift, performance, error analysis, ensemble comparison, misclassification explorer |
| **Monitoring stack** | SQLite prediction analytics, PSI/KL/Chi² drift detection, label feedback loop |
| **Auto-retraining** | Drift-triggered retraining with 2-hour cooldown guard |
| **CI/CD** | GitHub Actions: lint → test matrix (3.10 + 3.11) → security scan → smoke test → Docker build |
| **Docker** | Multi-stage build + docker-compose for API + monitoring |

---

## 🗂 Project Structure

```
.
├── sentiment_analysis_model.py   # Core ML pipeline (train + predict)
├── dashboard.py                  # Streamlit dashboard (8 tabs)
├── transformer_features.py       # HuggingFace MiniLM feature extractor
├── data_loader.py                # Multi-source dataset loader
├── src/
│   ├── api/app.py                # FastAPI REST API
│   ├── monitoring/
│   │   ├── analytics.py          # SQLite prediction analytics store
│   │   ├── drift.py              # PSI / KL / Chi² drift detection
│   │   ├── performance.py        # F1 / accuracy performance monitor
│   │   └── retraining.py         # Drift-triggered retraining pipeline
│   ├── evaluation/
│   │   ├── benchmark.py          # Classical vs Transformer benchmarking suite
│   │   └── error_analysis.py     # Confusion matrix, hard examples, N-gram patterns
│   ├── preprocessing/            # Negation, slang, domain adaptation
│   ├── feature_engineering/      # Emoji embeddings, hashtag features
│   ├── training/                 # Optuna tuning, calibration, SMOTE
│   └── serving/                  # Model versioning, persistence (SHA256)
├── tests/                        # 136 unit + integration tests
├── configs/                      # YAML configuration files
├── Dockerfile                    # Multi-stage production build
├── docker-compose.yml            # API + monitoring stack
├── .github/workflows/ci.yml      # GitHub Actions CI pipeline
└── requirements.txt              # All dependencies
```

---

## 🚀 Quickstart

### 1. Clone and install

```bash
git clone https://github.com/abdu2030/Sentimental-analysis.git
cd Sentimental-analysis
python -m venv venv && venv\Scripts\activate   # Windows
# source venv/bin/activate                     # Mac/Linux
pip install -r requirements.txt
```

### 2. Download NLTK data

```bash
python -c "import nltk; [nltk.download(c) for c in ['vader_lexicon','stopwords','wordnet','averaged_perceptron_tagger']]"
```

### 3. Launch the Streamlit Dashboard

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501` with 8 tabs for prediction, analytics, drift monitoring, and more.

### 4. Launch the REST API

```bash
uvicorn src.api.app:app --reload --port 8000
```

Or with Docker:

```bash
docker-compose up --build
```

---

## 🔌 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Single-text sentiment prediction |
| `POST` | `/batch` | Async batch prediction (returns job ID) |
| `GET` | `/batch/{job_id}` | Poll batch job status + results |
| `POST` | `/explain` | LIME/SHAP feature attribution |
| `GET` | `/health` | Service liveness check |
| `GET` | `/analytics/summary` | Prediction volume, distribution, latency |
| `GET` | `/monitoring/drift` | Live PSI / KL / Chi² drift report |
| `POST` | `/monitoring/label` | Submit ground-truth label for accuracy tracking |

**Example:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing! 😍"}'
```

```json
{
  "sentiment": "Positive",
  "score": 0.934,
  "confidence": "HIGH",
  "probabilities": {"Positive": 0.934, "Neutral": 0.042, "Negative": 0.024},
  "sarcasm_detected": false,
  "mode": "hybrid"
}
```

---

## 📊 Dashboard Tabs

| Tab | What it does |
|-----|-------------|
| 🔮 **Live Predict** | Single-text inference with confidence gauge and probability bars |
| 📦 **Batch Predict** | CSV upload or paste — batch analysis with pie chart + CSV export |
| 📊 **Analytics** | Volume over time, sentiment distribution, latency percentiles (sliding window) |
| 🌊 **Drift Monitor** | Live PSI / KL / Chi² report — flags WARNING / MODERATE / SEVERE |
| 📈 **Performance** | Accuracy, per-class F1/Precision/Recall, label feedback submission |
| 🔍 **Error Analysis** | Upload labelled CSV → confusion matrix, hardest examples, N-gram error patterns |
| ⚔️ **Ensemble Comparison** | Classical Stacking vs Transformer Stacking side-by-side (accuracy, latency, memory) |
| 🕵️ **Misclassification Explorer** | Filter errors by class / keyword / confidence + word frequency heatmap |

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

**Result: 136 passed, 0 failed** (Python 3.10 & 3.11)

Run with coverage report:

```bash
pytest tests/ --cov=src --cov-report=term-missing
```

---

## 🔬 Benchmarking

Compare classical TF-IDF stacking vs transformer-augmented stacking:

```bash
python src/evaluation/benchmark.py
```

Outputs a Markdown comparison table and writes `logs/benchmark_results.json`, which the **Ensemble Comparison** dashboard tab reads automatically.

---

## 🐳 Docker

```bash
# Build and start the full stack
docker-compose up --build

# API:       http://localhost:8000
# Docs:      http://localhost:8000/docs
```

---

## ⚙️ CI/CD Pipeline

Every push and pull request to `main` or `develop` triggers:

```
Lint (flake8)
  └─► Test Matrix (Python 3.10 + 3.11, coverage ≥ 60%)
        └─► Security Scan (bandit)
              └─► Model Smoke Test
                    └─► Docker Build Validation
```

---

## 🏗 Architecture Highlights

- **Pydantic v2** for all API schema and configuration validation
- **SQLite + file locks** for concurrent-safe analytics writes
- **Daemon thread** retraining scheduler — no blocking of the main API
- **PSI > 0.25 = SEVERE** drift threshold with 2-hour retraining cooldown
- **SHA256 integrity checks** on every persisted model file
- **`tracemalloc`** for in-process memory benchmarking (zero extra dependencies)
- **HuggingFace `transformers` + `torch`** used directly for embeddings (mean-pooled, 384-dim)

---

## 📁 Data Sources

| Dataset | Size | Role |
|---------|------|------|
| Sentiment140 | 100K rows (sampled) | Core training signal |
| TweetEval Sentiment | ~32K rows | Linguistic variety |
| 1K Emoji Tweets | ~1K rows | Emoji sentiment signal |
| TweetEval Emoji (mapped) | variable | Positive emoji reinforcement |
| Emoji Sentiment Ranking CSV | 514 emojis | Hybrid scoring at inference time |

---

## 🐛 Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| NLTK data missing | Run the NLTK download command above |
| HuggingFace download fails | Check internet connection; models are cached after first download |
| `sentence-transformers` crash on Windows | Already resolved — using `transformers` + `torch` directly |
| Dashboard not loading | Ensure `streamlit` is installed: `pip install streamlit` |
