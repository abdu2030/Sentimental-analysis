"""
Model Benchmarking Suite (Commit 27).

Compares Classical ML stacking classifier vs. Transformer-augmented stacking classifier on:
  1. Classification Metrics (Accuracy, F1-macro, F1-weighted, Precision, Recall)
  2. Latency Percentiles (p50, p90, p95, p99 in milliseconds)
  3. Throughput (texts per second)
  4. Memory Overhead during inference (MB)
  5. Training time (seconds)

Saves results to `logs/benchmark_results.json`.
"""

import os
import json
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from sentiment_analysis_model import SentimentModule
from src.utils.logger import get_logger

logger = get_logger("Benchmark")

RESULTS_FILE = Path("logs/benchmark_results.json")


def generate_benchmark_data(num_samples: int = 150) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate mock/synthetic data for benchmarking training and evaluation."""
    np.random.seed(42)
    
    # Vocabulary of words
    pos_words = ["great", "awesome", "love", "amazing", "best", "perfect", "good", "happy", "excellent", "superb"]
    neg_words = ["bad", "terrible", "worst", "awful", "hate", "disappointed", "poor", "waste", "dreadful", "broken"]
    neu_words = ["okay", "fine", "average", "medium", "normal", "expected", "standard", "okayish", "passable", "neutral"]

    texts = []
    labels = []
    
    for i in range(num_samples):
        label = np.random.choice([0, 1, 2])  # 0=Negative, 1=Neutral, 2=Positive
        if label == 2:
            words = np.random.choice(pos_words, size=3, replace=True).tolist() + ["product", "service", "experience"]
        elif label == 0:
            words = np.random.choice(neg_words, size=3, replace=True).tolist() + ["product", "service", "experience"]
        else:
            words = np.random.choice(neu_words, size=3, replace=True).tolist() + ["product", "service", "experience"]
        
        np.random.shuffle(words)
        texts.append(" ".join(words))
        labels.append(label)

    df = pd.DataFrame({"text": texts, "sentiment": labels})
    
    # Split into train/test
    train_df = df.iloc[: int(num_samples * 0.8)].copy()
    test_df = df.iloc[int(num_samples * 0.8) :].copy()
    return train_df, test_df


def benchmark_model(
    name: str, use_transformer: bool, train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Dict[str, Any]:
    """Train, evaluate, and benchmark a single configuration of SentimentModule."""
    logger.info(f"Starting benchmark for: {name} (use_transformer={use_transformer})")
    
    # ── 1. Training Benchmarking ──────────────────────────────────────────────
    t_start = time.perf_counter()
    
    module = SentimentModule(use_smote=False, use_transformer=use_transformer)
    module._init_emoji_fallback()
    module.df = train_df.copy()
    
    module.preprocess()
    module.vectorize()
    module.build_model()
    module.train()
    
    train_time = time.perf_counter() - t_start
    logger.info(f"{name} trained in {train_time:.2f} seconds.")

    # ── 2. Classification Metrics ─────────────────────────────────────────────
    test_texts = test_df["text"].tolist()
    y_true = test_df["sentiment"].tolist()
    
    # Map raw module outputs (2, 1, 0) back to classes
    # 0 -> Negative, 1 -> Neutral, 2 -> Positive
    sentiment_map = {"Negative": 0, "Neutral": 1, "Positive": 2}
    
    predictions = []
    for text in test_texts:
        res = module.predict(text)
        predictions.append(sentiment_map.get(res["sentiment"], 1))

    acc = accuracy_score(y_true, predictions)
    prec, rec, f1_macro, _ = precision_recall_fscore_support(y_true, predictions, average="macro", zero_division=0)
    _, _, f1_weighted, _ = precision_recall_fscore_support(y_true, predictions, average="weighted", zero_division=0)

    # ── 3. Latency & Throughput ───────────────────────────────────────────────
    latencies = []
    
    # Warmup
    for _ in range(5):
        module.predict("Warmup text.")

    # Measure
    for text in test_texts:
        t0 = time.perf_counter()
        module.predict(text)
        latencies.append((time.perf_counter() - t0) * 1000.0)  # ms

    p50 = float(np.percentile(latencies, 50))
    p90 = float(np.percentile(latencies, 90))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))
    mean_latency = float(np.mean(latencies))
    
    throughput = len(test_texts) / (sum(latencies) / 1000.0)

    # ── 4. Memory Overhead ───────────────────────────────────────────────────
    tracemalloc.start()
    tracemalloc.reset_peak()
    
    # Run batch inference to trigger peak memory allocation
    for text in test_texts:
        module.predict(text)
        
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    peak_memory_mb = peak_bytes / (1024 * 1024)

    return {
        "model_name": name,
        "use_transformer": use_transformer,
        "metrics": {
            "accuracy": round(acc, 4),
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_weighted": round(f1_weighted, 4),
        },
        "performance": {
            "training_time_s": round(train_time, 2),
            "mean_latency_ms": round(mean_latency, 2),
            "p50_latency_ms": round(p50, 2),
            "p90_latency_ms": round(p90, 2),
            "p95_latency_ms": round(p95, 2),
            "p99_latency_ms": round(p99, 2),
            "throughput_qps": round(throughput, 2),
            "peak_memory_mb": round(peak_memory_mb, 2),
        },
    }


def run_benchmark_suite(num_samples: int = 150) -> Dict[str, Any]:
    """Run full benchmarking suite and save results to logs/benchmark_results.json."""
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    train_df, test_df = generate_benchmark_data(num_samples)
    
    # Benchmark Classical Stacking Classifier
    classical_results = benchmark_model(
        "Classical Stacking (TF-IDF + Emoji)", False, train_df, test_df
    )
    
    # Benchmark Transformer Stacking Classifier
    transformer_results = benchmark_model(
        "Transformer-Augmented Stacking (MiniLM)", True, train_df, test_df
    )
    
    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_train_samples": len(train_df),
        "num_test_samples": len(test_df),
        "models": {
            "classical": classical_results,
            "transformer": transformer_results,
        },
    }
    
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
        
    logger.info(f"Benchmark results successfully written to {RESULTS_FILE}")
    return results


def print_comparison_table(results: Dict[str, Any]):
    """Print a clean comparison table in Markdown format."""
    c = results["models"]["classical"]
    t = results["models"]["transformer"]
    
    print("\n# Model Benchmark Comparison\n")
    print("| Metric / Resource | Classical Stacking | Transformer Stacking | Comparison / Shift |")
    print("| --- | --- | --- | --- |")
    
    # Metrics
    for k in ["accuracy", "f1_macro", "f1_weighted"]:
        cv = c["metrics"][k]
        tv = t["metrics"][k]
        diff = tv - cv
        sign = "+" if diff >= 0 else ""
        print(f"| {k.title().replace('_', ' ')} | {cv:.4f} | {tv:.4f} | {sign}{diff:.4f} |")
        
    # Latency & QPS
    for k, unit in [("mean_latency_ms", "ms"), ("p95_latency_ms", "ms"), ("throughput_qps", "qps"), ("peak_memory_mb", "MB"), ("training_time_s", "s")]:
        cv = c["performance"][k]
        tv = t["performance"][k]
        ratio = tv / cv if cv > 0 else 0
        print(f"| {k.title().replace('_', ' ')} | {cv} {unit} | {tv} {unit} | {ratio:.2f}x |")
    print("\n")


if __name__ == "__main__":
    suite_results = run_benchmark_suite()
    print_comparison_table(suite_results)
