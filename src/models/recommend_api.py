from __future__ import annotations

import difflib
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics.pairwise import linear_kernel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.settings import MODEL_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR


RECOMMENDER_MODEL_PATH = MODEL_DIR / "content_recommender.pkl"


def _normalize_title(title: str) -> str:
    cleaned = str(title).lower().replace("(", " ").replace(")", " ")
    return " ".join(cleaned.replace("-", " ").split())


@lru_cache(maxsize=1)
def _load_movies() -> pd.DataFrame:
    for candidate in (
        PROCESSED_DATA_DIR / "movies_clean.csv",
        RAW_DATA_DIR / "movielens_movies.csv",
    ):
        if candidate.exists():
            data = pd.read_csv(candidate)
            if "title" in data.columns:
                data = data.copy()
                data["title"] = data["title"].fillna("").astype(str)
                data["genres"] = data.get("genres", pd.Series(index=data.index, dtype="object")).fillna("").astype(str)
                data["normalized_title"] = data["title"].map(_normalize_title)
                return data

    return pd.DataFrame()


@lru_cache(maxsize=1)
def _load_model() -> dict | None:
    if not RECOMMENDER_MODEL_PATH.exists():
        return None

    try:
        return joblib.load(RECOMMENDER_MODEL_PATH)
    except Exception:
        return None


def _find_best_match(query: str, normalized_titles: list[str]) -> int | None:
    normalized_query = _normalize_title(query)
    if not normalized_query:
        return None

    for index, normalized_title in enumerate(normalized_titles):
        if normalized_query == normalized_title:
            return index

    for index, normalized_title in enumerate(normalized_titles):
        if normalized_query in normalized_title:
            return index

    closest = difflib.get_close_matches(normalized_query, normalized_titles, n=1, cutoff=0.45)
    if not closest:
        return None

    return normalized_titles.index(closest[0])


def _fallback_recommendations(df: pd.DataFrame, index: int, top_k: int) -> list[str]:
    genre_value = str(df.iloc[index].get("genres", "")).strip()
    if not genre_value:
        return []

    primary_genre = genre_value.split("|")[0].strip()
    if not primary_genre:
        return []

    matches = df[
        df["genres"].str.contains(primary_genre, case=False, na=False)
        & (df.index != index)
    ]
    return matches["title"].dropna().head(top_k).tolist()


def recommend_movies(movie_title: str, top_k: int = 5) -> list[str]:
    df = _load_movies()
    if df.empty:
        return []

    titles = df["title"].tolist()
    normalized_titles = df["normalized_title"].tolist()
    index = _find_best_match(movie_title, normalized_titles)
    if index is None:
        return []

    model = _load_model()
    if model is None:
        return _fallback_recommendations(df, index, top_k)

    try:
        tfidf_matrix = model["tfidf_matrix"]
        similarities = linear_kernel(tfidf_matrix[index:index + 1], tfidf_matrix).flatten()
        ranked_indexes = similarities.argsort()[::-1]

        recommendations: list[str] = []
        selected_title = titles[index]
        for candidate_index in ranked_indexes:
            candidate_title = titles[candidate_index]
            if candidate_title == selected_title:
                continue
            if candidate_title not in recommendations:
                recommendations.append(candidate_title)
            if len(recommendations) >= top_k:
                break

        return recommendations
    except Exception:
        return _fallback_recommendations(df, index, top_k)
