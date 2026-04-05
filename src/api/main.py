from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.models.anomaly import predict_anomaly
from src.models.recommend_api import recommend_movies
from src.settings import MODEL_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR


app = FastAPI(title="StreamIQ API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


SENTIMENT_MODEL_PATHS = (
    MODEL_DIR / "sentiment_clf.pkl",
    MODEL_DIR / "sentiment_model.pkl",
)
POPULARITY_MODEL_PATH = MODEL_DIR / "popularity_model.pkl"


def safe_load(path: Path):
    try:
        return joblib.load(path)
    except Exception:
        return None


def load_sentiment_model():
    for path in SENTIMENT_MODEL_PATHS:
        if path.exists():
            model = safe_load(path)
            if model is not None:
                return model
    return None


def load_popularity_bundle():
    if not POPULARITY_MODEL_PATH.exists():
        return None
    return safe_load(POPULARITY_MODEL_PATH)


sentiment_clf = load_sentiment_model()
popularity_bundle = load_popularity_bundle()


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1)


class PopularityRequest(BaseModel):
    features: dict


class AnomalyInput(BaseModel):
    like_view_ratio: float = Field(..., ge=0)
    comments_view_ratio: float = Field(..., ge=0)


@app.get("/")
def root():
    return {
        "message": "StreamIQ API is running",
        "status": "ok",
    }


@app.get("/health")
def healthcheck():
    recommendation_ready = any(
        path.exists()
        for path in (
            MODEL_DIR / "content_recommender.pkl",
            PROCESSED_DATA_DIR / "movies_clean.csv",
            RAW_DATA_DIR / "movielens_movies.csv",
        )
    )
    return {
        "status": "ok",
        "models": {
            "sentiment": sentiment_clf is not None,
            "popularity": popularity_bundle is not None,
            "anomaly": (MODEL_DIR / "anomaly_detector.pkl").exists(),
            "recommendation": recommendation_ready,
        },
    }


@app.post("/predict_sentiment")
def predict_sentiment(req: SentimentRequest):
    if sentiment_clf is None:
        raise HTTPException(status_code=503, detail="Sentiment model is not available.")

    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text input cannot be empty.")

    try:
        prediction = sentiment_clf.predict([text])[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sentiment prediction failed: {exc}") from exc

    confidence_score = None
    confidence_label = "Unavailable"

    if hasattr(sentiment_clf, "predict_proba"):
        try:
            probabilities = sentiment_clf.predict_proba([text])[0]
            confidence_score = float(max(probabilities))

            if confidence_score >= 0.80:
                confidence_label = "High"
            elif confidence_score >= 0.60:
                confidence_label = "Medium"
            else:
                confidence_label = "Low"
        except Exception:
            confidence_label = "Unavailable"

    return {
        "sentiment": str(prediction),
        "confidence": confidence_label,
        "confidence_score": confidence_score,
    }


def _build_popularity_frame(features: dict, input_fields: list[str]) -> pd.DataFrame:
    release_year = int(float(features.get("release_year", 2000)))
    avg_rating = float(features.get("avg_rating", 3.0))
    genre = str(features.get("genre", "Drama")).strip() or "Drama"

    payload = {
        "release_year": max(1900, min(release_year, 2035)),
        "avg_rating": max(0.0, min(avg_rating, 5.0)),
        "genre": genre,
    }
    return pd.DataFrame([{field: payload.get(field) for field in input_fields}])


def _percentile_score(sorted_targets: np.ndarray, predicted_value: float) -> float:
    if sorted_targets.size == 0:
        return 0.0

    rank = np.searchsorted(sorted_targets, predicted_value, side="right")
    return float(round((rank / len(sorted_targets)) * 100, 2))


@app.post("/predict_popularity")
def predict_popularity(req: PopularityRequest):
    if popularity_bundle is None:
        raise HTTPException(status_code=503, detail="Popularity model is not available.")

    try:
        pipeline = popularity_bundle["pipeline"]
        input_fields = popularity_bundle.get("input_fields", ["release_year", "avg_rating", "genre"])
        sorted_targets = np.asarray(popularity_bundle.get("sorted_targets", []), dtype=float)

        feature_frame = _build_popularity_frame(req.features, input_fields)
        prediction_log = float(pipeline.predict(feature_frame)[0])
        predicted_engagement = max(0.0, float(np.expm1(prediction_log)))
        popularity_score = _percentile_score(sorted_targets, predicted_engagement)

        return {
            "predicted_engagement": round(predicted_engagement, 2),
            "popularity_score": popularity_score,
            "source": "trained_model",
            "message": "Popularity estimate created successfully.",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Popularity prediction failed: {exc}") from exc


@app.post("/detect_anomaly")
def detect_anomaly(data: AnomalyInput):
    try:
        result = predict_anomaly(data.like_view_ratio, data.comments_view_ratio)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Anomaly detection failed: {exc}") from exc

    if result["prediction"] is None:
        raise HTTPException(status_code=503, detail=result["message"])

    return {
        "is_anomaly": result["prediction"] == -1,
        "prediction": result["prediction"],
        "anomaly_score": result["score"],
        "message": result["message"],
        "like_view_ratio": result["like_view_ratio"],
        "comments_view_ratio": result["comments_view_ratio"],
    }


@app.get("/recommend")
def recommend(movie: str):
    query = movie.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Movie name cannot be empty.")

    try:
        recommendations = recommend_movies(query, top_k=8)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {exc}") from exc

    if not recommendations:
        return {
            "recommendations": [],
            "message": "No close recommendation match was found.",
        }

    return {
        "recommendations": recommendations,
        "message": "Recommendations fetched successfully.",
    }
