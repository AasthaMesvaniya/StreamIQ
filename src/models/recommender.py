from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.settings import MODEL_DIR, PROCESSED_DATA_DIR


MODEL_PATH = MODEL_DIR / "content_recommender.pkl"


def _normalize_title(title: str) -> str:
    return " ".join(str(title).lower().replace("(", " ").replace(")", " ").split())


def train_recommender() -> bool:
    movies_path = PROCESSED_DATA_DIR / "movies_clean.csv"
    if not movies_path.exists():
        print("movies_clean.csv not found. Run data preparation first.")
        return False

    movies = pd.read_csv(movies_path)
    if movies.empty or "title" not in movies.columns:
        print("movies_clean.csv is empty or missing the title column.")
        return False

    movies = movies.copy()
    movies["title"] = movies["title"].fillna("").astype(str)
    movies["genres"] = movies.get("genres", pd.Series(index=movies.index, dtype="object")).fillna("").astype(str)
    movies["content_text"] = (
        movies["title"]
        + " "
        + movies["genres"].str.replace("|", " ", regex=False)
    ).str.strip()
    movies["normalized_title"] = movies["title"].map(_normalize_title)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5_000,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(movies["content_text"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "tfidf_matrix": tfidf_matrix,
            "titles": movies["title"].tolist(),
            "normalized_titles": movies["normalized_title"].tolist(),
            "genres": movies["genres"].tolist(),
        },
        MODEL_PATH,
    )

    print(f"Saved recommender model to {MODEL_PATH}")
    return True


if __name__ == "__main__":
    train_recommender()
