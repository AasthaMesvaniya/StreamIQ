from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.settings import MODEL_DIR, PROCESSED_DATA_DIR


MODEL_PATH = MODEL_DIR / "anomaly_detector.pkl"


def train_anomaly():
    path = PROCESSED_DATA_DIR / "youtube_trending_clean.csv"

    if not path.exists():
        print("youtube_trending_clean.csv not found.")
        return False

    df = pd.read_csv(path)

    if df.empty:
        print("Dataset is empty.")
        return False

    likes = df["likes"] if "likes" in df.columns else pd.Series([0] * len(df))
    views = df["views"] if "views" in df.columns else pd.Series([1] * len(df))

    if "comment_count" in df.columns:
        comments = df["comment_count"]
    elif "comments" in df.columns:
        comments = df["comments"]
    else:
        comments = pd.Series([0] * len(df))

    df["like_view_ratio"] = likes / (views + 1)
    df["comments_view_ratio"] = comments / (views + 1)

    features = df[["like_view_ratio", "comments_view_ratio"]].fillna(0)

    if len(features) < 2:
        print("Not enough rows to train anomaly detector.")
        return False

    model = IsolationForest(contamination=0.01, random_state=42)
    model.fit(features)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved anomaly detector at: {MODEL_PATH}")
    return True


@lru_cache(maxsize=1)
def load_anomaly_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def predict_anomaly(like_view_ratio, comments_view_ratio):
    model = load_anomaly_model()

    if model is None:
        return {
            "status": "Model not found",
            "message": "Please train the anomaly model first.",
            "prediction": None,
            "score": None,
            "like_view_ratio": like_view_ratio,
            "comments_view_ratio": comments_view_ratio
        }

    input_data = pd.DataFrame(
        [[like_view_ratio, comments_view_ratio]],
        columns=["like_view_ratio", "comments_view_ratio"]
    )

    prediction = model.predict(input_data)[0]
    score = model.decision_function(input_data)[0]

    if prediction == -1:
        status = "Anomaly detected"
        message = "This engagement pattern looks unusual."
    else:
        status = "Normal activity"
        message = "This engagement pattern looks normal."

    return {
        "status": status,
        "message": message,
        "prediction": int(prediction),
        "score": float(score),
        "like_view_ratio": float(like_view_ratio),
        "comments_view_ratio": float(comments_view_ratio)
    }


if __name__ == "__main__":
    train_anomaly()
