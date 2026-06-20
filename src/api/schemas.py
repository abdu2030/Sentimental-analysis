"""
Pydantic schemas for the sentiment analysis REST API.
"""
from pydantic import BaseModel, Field
from typing import Dict, List, Optional


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to classify")

    class Config:
        json_schema_extra = {
            "example": {"text": "I absolutely love this product! It's amazing."}
        }

class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=100, description="List of texts to classify")

    class Config:
        json_schema_extra = {
            "example": {"texts": ["I love this!", "This is terrible.", "It's okay I guess."]}
        }

class EmojiTag(BaseModel):
    emoji: str
    score: float
    source: str

class PredictResponse(BaseModel):
    text: str
    cleaned_text: str
    sentiment: str
    score: float
    confidence: str
    probabilities: Dict[str, float]
    mode: str
    sarcasm_detected: bool
    sarcasm_probability: float
    emoji_tags: Optional[List[dict]] = None

class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]
    count: int
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str

class ExplainRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Text to explain")

class Attribution(BaseModel):
    word: str
    score: float

class ExplainResponse(BaseModel):
    text: str
    cleaned_text: str
    predicted_sentiment: str
    confidence: float
    attributions: List[Attribution]

class AsyncBatchSubmitRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=10_000,
                             description="List of texts to classify asynchronously")

    class Config:
        json_schema_extra = {
            "example": {"texts": ["I love this!", "Terrible!", "Just okay."]}
        }

class AsyncBatchSubmitResponse(BaseModel):
    job_id: str
    status: str
    text_count: int
    message: str

class AsyncBatchJobResponse(BaseModel):
    job_id: str
    status: str
    text_count: int
    done_count: Optional[int] = None
    results: Optional[List[PredictResponse]] = None
    error: Optional[str] = None
    latency_ms: Optional[float] = None
    created_at: Optional[float] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
