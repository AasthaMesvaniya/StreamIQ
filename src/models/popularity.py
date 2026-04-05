from __future__ import annotations

import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.settings import MODEL_DIR, PROCESSED_DATA_DIR


MODEL_PATH = MODEL_DIR / "popularity_model.pkl"
INPUT_FIELDS = ["release_year", "avg_rating", "genre"]


def _extract_year(title: str) -> int:
    match = re.search(r"\((\d{4})\)", str(title))
    return int(match.group(1)) if match else 2000


def train_popularity() -> bool:
    movies_path = PROCESSED_DATA_DIR / "movies_clean.csv"
    ratings_path = PROCESSED_DATA_DIR / "ratings_clean.csv"

    if not movies_path.exists() or not ratings_path.exists():
        print("movies_clean.csv or ratings_clean.csv is missing.")
        return False

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    if movies.empty or ratings.empty:
        print("Movies or ratings dataset is empty.")
        return False

    ratings_summary = (
        ratings.groupby("movieId")
        .agg(avg_rating=("rating", "mean"), vote_count=("rating", "size"))
        .reset_index()
    )

    dataset = movies.merge(ratings_summary, on="movieId", how="inner")
    if dataset.empty:
        print("No overlap found between movie and rating datasets.")
        return False

    dataset = dataset.copy()
    dataset["release_year"] = dataset["title"].map(_extract_year)
    if "genres" in dataset.columns:
        genre_series = dataset["genres"]
    else:
        genre_series = pd.Series(["Unknown"] * len(dataset), index=dataset.index)
    dataset["genre"] = genre_series.fillna("Unknown").astype(str).str.split("|").str[0]
    dataset["avg_rating"] = dataset["avg_rating"].astype(float)
    dataset["vote_count"] = dataset["vote_count"].astype(float)
    dataset["target"] = np.log1p(dataset["vote_count"])

    features = dataset[INPUT_FIELDS]
    target = dataset["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )

    preprocessing = ColumnTransformer(
        transformers=[
            ("genre", OneHotEncoder(handle_unknown="ignore"), ["genre"]),
        ],
        remainder="passthrough",
    )
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessing),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=250,
                    max_depth=16,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    rmse = np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(predictions)))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "input_fields": INPUT_FIELDS,
            "sorted_targets": np.sort(dataset["vote_count"].values),
            "rmse": float(rmse),
        },
        MODEL_PATH,
    )

    print(f"Saved popularity model to {MODEL_PATH}")
    print(f"Popularity RMSE (engagement proxy): {rmse:.2f}")
    return True


if __name__ == "__main__":
    train_popularity()
