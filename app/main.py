import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .model import ABSAPredictor
from .schemas import (
    PredictRequest, BatchPredictRequest,
    PredictResponse, BatchPredictResponse, HealthResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

predictor: ABSAPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model 1 lần khi startup — không load per-request."""
    global predictor
    logger.info("Loading model...")
    predictor = ABSAPredictor(
        model_path="models/tfidf_linear.pkl",
        weight_path="models/tfidf_weight_mat.npy",
    )
    logger.info("Model loaded ✓")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="ViCloABSA API",
    description=(
        "Aspect-Based Sentiment Analysis cho bình luận thời trang tiếng Việt. "
        "5 aspect: Material, Design, Price, Service, General. "
        "4 sentiment: None, Positive, Neutral, Negative."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Cho phép gọi từ frontend / notebook khác origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # production: giới hạn domain cụ thể
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None,
        version=app.version,
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(req: PredictRequest):
    """Phân tích 1 bình luận."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model chưa load")

    t0 = time.perf_counter()
    try:
        preds = predictor.predict([req.comment])[0]
    except Exception as e:
        logger.exception("Predict error")
        raise HTTPException(status_code=500, detail=str(e))

    latency = (time.perf_counter() - t0) * 1000
    return PredictResponse(
        comment=req.comment,
        predictions=preds,
        latency_ms=round(latency, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
async def predict_batch(req: BatchPredictRequest):
    """Phân tích nhiều bình luận cùng lúc (tối đa 100)."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model chưa load")

    t0 = time.perf_counter()
    try:
        all_preds = predictor.predict(req.comments)
    except Exception as e:
        logger.exception("Batch predict error")
        raise HTTPException(status_code=500, detail=str(e))

    total_latency = (time.perf_counter() - t0) * 1000
    results = [
        PredictResponse(comment=c, predictions=p, latency_ms=0.0)
        for c, p in zip(req.comments, all_preds)
    ]
    return BatchPredictResponse(
        results=results,
        total_latency_ms=round(total_latency, 2),
    )