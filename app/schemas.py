from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    comment: str = Field(..., min_length=1, max_length=2000,
                         description="Bình luận tiếng Việt cần phân tích")


class BatchPredictRequest(BaseModel):
    comments: list[str] = Field(..., min_length=1, max_length=100)


class AspectPrediction(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class PredictResponse(BaseModel):
    comment: str
    predictions: dict[str, AspectPrediction]
    latency_ms: float


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str