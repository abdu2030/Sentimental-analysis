"""
FastAPI application for the Sentiment Analysis system.

Endpoints:
  GET  /health              - Health check with model status
  POST /predict             - Classify a single text
  POST /predict/batch       - Classify a batch of texts
  POST /explain             - Explain a single prediction
"""
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.api.schemas import (
    PredictRequest, PredictResponse,
    BatchPredictRequest, BatchPredictResponse,
    HealthResponse, ExplainRequest, ExplainResponse, Attribution,
    AsyncBatchSubmitRequest, AsyncBatchSubmitResponse, AsyncBatchJobResponse,
)
from src.utils.logger import get_logger

logger = get_logger("API")

VERSION = "2.0.0"

# ── Lifespan: warm up the model before accepting traffic ─────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("API starting up - warming up model...")
    try:
        from src.api.model_loader import get_model
        get_model()
        logger.info("Model warm-up complete.")
    except Exception as e:
        logger.warning(f"Model warm-up failed (cold start will occur): {e}")
    yield
    logger.info("API shutting down.")

# ── App factory ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sentiment Analysis API",
    description=(
        "Production-grade 3-class (Positive / Neutral / Negative) sentiment analysis API. "
        "Built with a stacking classifier (LR + NB → CalibratedSVM), emoji embeddings, "
        "negation handling, slang normalisation, and a VADER-based emoji fallback scorer."
    ),
    version=VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Helpers ───────────────────────────────────────────────────────────────────
def _prediction_to_response(raw: dict) -> PredictResponse:
    """Convert raw predict() dict to a validated PredictResponse."""
    return PredictResponse(
        text=raw.get("text", ""),
        cleaned_text=raw.get("cleaned_text", ""),
        sentiment=raw.get("sentiment", "Unknown"),
        score=float(raw.get("score", 0.0)),
        confidence=raw.get("confidence", "Low"),
        probabilities={k: float(v) for k, v in raw.get("probabilities", {}).items()},
        mode=raw.get("mode", "ml_only"),
        sarcasm_detected=bool(raw.get("sarcasm_detected", False)),
        sarcasm_probability=float(raw.get("sarcasm_probability", 0.0)),
        emoji_tags=raw.get("emoji_tags") or [],
    )

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health():
    """Return API health and model load status."""
    from src.api.model_loader import get_model
    try:
        module = get_model()
        loaded = module is not None
    except Exception:
        loaded = False
    return HealthResponse(status="ok", model_loaded=loaded, version=VERSION)


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(request: PredictRequest):
    """
    Classify a single piece of text.

    Returns the predicted sentiment class, confidence band, per-class probabilities,
    sarcasm detection flag, and any emoji tags detected.
    """
    from src.api.model_loader import get_model
    module = get_model()
    if module is None or module.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    try:
        raw = module.predict(request.text)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    if raw is None:
        raise HTTPException(status_code=503, detail="Model not trained. Run the pipeline first.")

    # Log to analytics store (non-blocking best-effort)
    try:
        t1 = time.perf_counter()
        from src.monitoring.analytics import get_analytics_store
        get_analytics_store().log(
            raw,
            domain=getattr(module, "domain_name", "default"),
        )
    except Exception:
        pass

    return _prediction_to_response(raw)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(request: BatchPredictRequest):
    """
    Classify a batch of texts (up to 100).

    Returns predictions for each text along with total latency in milliseconds.
    """
    from src.api.model_loader import get_model
    module = get_model()
    if module is None or module.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    t0 = time.perf_counter()
    results = []
    for text in request.texts:
        try:
            t_item = time.perf_counter()
            raw = module.predict(text)
            item_latency_ms = (time.perf_counter() - t_item) * 1000
            if raw is not None:
                results.append(_prediction_to_response(raw))
                try:
                    from src.monitoring.analytics import get_analytics_store
                    get_analytics_store().log(
                        raw,
                        domain=getattr(module, "domain_name", "default"),
                        latency_ms=round(item_latency_ms, 2),
                    )
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"Skipping text due to error: {e}")

    latency_ms = (time.perf_counter() - t0) * 1000
    return BatchPredictResponse(results=results, count=len(results), latency_ms=round(latency_ms, 2))


@app.post("/explain", response_model=ExplainResponse, tags=["Explainability"])
def explain(request: ExplainRequest):
    """
    Explain a prediction via perturbation-based word attributions.

    Returns the predicted label and a ranked list of words with their
    contribution scores (positive = supports the predicted class).
    """
    from src.api.model_loader import get_model
    from src.evaluation.explain import PerturbationExplainer

    module = get_model()
    if module is None or module.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    try:
        explainer = PerturbationExplainer(module)
        raw = explainer.explain(request.text)
    except Exception as e:
        logger.error(f"Explanation error: {e}")
        raise HTTPException(status_code=500, detail=f"Explanation failed: {e}")

    return ExplainResponse(
        text=raw["text"],
        cleaned_text=raw["cleaned_text"],
        predicted_sentiment=raw["predicted_sentiment"],
        confidence=float(raw["confidence"]),
        attributions=[Attribution(word=w, score=s) for w, s in raw["attributions"]],
    )


@app.post("/predict/batch/async", response_model=AsyncBatchSubmitResponse, tags=["Async Inference"],
          status_code=202)
def submit_async_batch(request: AsyncBatchSubmitRequest):
    """
    Submit a large batch of texts for asynchronous background processing.

    Returns immediately with a ``job_id``. Poll ``GET /predict/batch/jobs/{job_id}``
    to retrieve results when the job is complete. Supports up to 10,000 texts per job.
    """
    from src.api.batch_queue import get_batch_queue
    queue = get_batch_queue()
    job_id = queue.submit(request.texts)
    return AsyncBatchSubmitResponse(
        job_id=job_id,
        status="queued",
        text_count=len(request.texts),
        message=f"Job queued. Poll GET /predict/batch/jobs/{job_id} for results.",
    )


@app.get("/predict/batch/jobs/{job_id}", response_model=AsyncBatchJobResponse, tags=["Async Inference"])
def get_async_batch_job(job_id: str):
    """
    Poll the status and results of an async batch job.

    Returns status (``queued`` / ``running`` / ``done`` / ``failed``) and,
    once complete, the full prediction results for every submitted text.
    """
    from src.api.batch_queue import get_batch_queue
    queue = get_batch_queue()
    job = queue.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    results = None
    done_count = None
    if job.status.value == "done" and job.results:
        results = [_prediction_to_response(r) for r in job.results]
        done_count = len(results)

    return AsyncBatchJobResponse(
        job_id=job.job_id,
        status=job.status.value,
        text_count=len(job.texts),
        done_count=done_count,
        results=results,
        error=job.error,
        latency_ms=job.duration_ms(),
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


@app.get("/analytics/summary", tags=["Monitoring"])
def analytics_summary(
    hours: float = 24.0,
    domain: Optional[str] = None,
):
    """
    Return live prediction analytics for the last N hours.

    Query params:
      - hours: Look-back window in hours (default 24). Use 0 for all time.
      - domain: Filter by domain name (e.g. 'finance'). Omit for all domains.

    Returns sentiment distribution, confidence breakdown, hourly volume,
    latency percentiles, total count, and sarcasm rate.
    """
    import time as _time
    from src.monitoring.analytics import get_analytics_store

    since_epoch = (_time.time() - hours * 3600) if hours > 0 else None
    store = get_analytics_store()

    return {
        "window_hours": hours,
        "domain_filter": domain,
        "total_predictions": store.total_predictions(since_epoch),
        "sentiment_distribution": store.sentiment_distribution(since_epoch, domain),
        "confidence_distribution": store.confidence_distribution(since_epoch, domain),
        "volume_over_time": store.volume_over_time(
            bucket_seconds=3600, since_epoch=since_epoch, domain=domain
        ),
        "latency_percentiles_ms": store.latency_percentiles(since_epoch, domain),
        "sarcasm_rate": store.sarcasm_rate(since_epoch),
    }


@app.get("/monitoring/performance", tags=["Monitoring"])
def monitoring_performance(hours: float = 24.0):
    """
    Return rolling classification performance metrics.

    When ground-truth labels have been submitted via POST /monitoring/label,
    returns per-class precision, recall, F1, and accuracy.
    Always returns population statistics (distribution, latency, confidence).

    Query params:
      - hours: Look-back window in hours (default 24). Use 0 for all time.
    """
    from src.monitoring.analytics import get_analytics_store
    from src.monitoring.performance import get_performance_monitor
    store   = get_analytics_store()
    monitor = get_performance_monitor(store)
    return monitor.summary(window_hours=hours)


@app.post("/monitoring/label", tags=["Monitoring"])
def monitoring_label(
    text_hash: str,
    predicted: str,
    ground_truth: str,
):
    """
    Submit a ground-truth label for a previously logged prediction.

    Args:
      text_hash:    SHA256 hex digest of the original input text.
      predicted:    The model's predicted class (as returned by /predict).
      ground_truth: The correct sentiment class (Positive / Neutral / Negative).

    Returns whether the label was newly inserted or already existed.
    """
    from src.monitoring.performance import get_label_store
    store = get_label_store()
    inserted = store.submit(text_hash, predicted, ground_truth)
    return {
        "text_hash":    text_hash,
        "predicted":    predicted,
        "ground_truth": ground_truth,
        "inserted":     inserted,
        "total_labels": store.count(),
    }
