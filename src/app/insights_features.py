from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.models.anomaly import load_anomaly_model
from src.settings import PROCESSED_DATA_DIR


@st.cache_data(show_spinner=False)
def load_processed_csv(file_name: str) -> pd.DataFrame:
    path = PROCESSED_DATA_DIR / file_name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_movie_analytics() -> pd.DataFrame:
    movies = load_processed_csv("movies_clean.csv")
    ratings = load_processed_csv("ratings_clean.csv")

    if movies.empty:
        return pd.DataFrame()

    movies = movies.copy()
    movies["title"] = movies["title"].fillna("").astype(str)
    movies["genres"] = movies.get("genres", "").fillna("").astype(str)
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)", expand=False).fillna("2000").astype(int)
    movies["decade"] = (movies["year"] // 10 * 10).astype(str) + "s"

    if ratings.empty:
        movies["avg_rating"] = 0.0
        movies["vote_count"] = 0
        return movies

    rating_summary = (
        ratings.groupby("movieId")
        .agg(avg_rating=("rating", "mean"), vote_count=("rating", "size"))
        .reset_index()
    )
    merged = movies.merge(rating_summary, on="movieId", how="left")
    merged["avg_rating"] = merged["avg_rating"].fillna(0.0)
    merged["vote_count"] = merged["vote_count"].fillna(0).astype(int)
    return merged


@st.cache_data(show_spinner=False)
def load_youtube_analytics() -> pd.DataFrame:
    youtube = load_processed_csv("youtube_trending_clean.csv")
    if youtube.empty:
        return pd.DataFrame()

    youtube = youtube.copy()
    youtube["views"] = youtube.get("views", 0).fillna(0)
    youtube["likes"] = youtube.get("likes", 0).fillna(0)
    youtube["comment_count"] = youtube.get("comment_count", 0).fillna(0)
    youtube["like_view_ratio"] = youtube["likes"] / (youtube["views"] + 1)
    youtube["comments_view_ratio"] = youtube["comment_count"] / (youtube["views"] + 1)
    return youtube


def get_available_genres() -> list[str]:
    movies = load_processed_csv("movies_clean.csv")
    if movies.empty or "genres" not in movies.columns:
        return ["Action", "Comedy", "Drama", "Romance", "Thriller"]

    genres: set[str] = set()
    for value in movies["genres"].dropna().astype(str):
        for genre in value.split("|"):
            cleaned = genre.strip()
            if cleaned and cleaned != "(no genres listed)":
                genres.add(cleaned)

    return sorted(genres) or ["Action", "Comedy", "Drama", "Romance", "Thriller"]


@st.cache_data(ttl=300, show_spinner=False)
def get_total_anomalies_from_data() -> int:
    youtube = load_youtube_analytics()
    model = load_anomaly_model()
    if youtube.empty or model is None:
        return 0

    features = youtube[["like_view_ratio", "comments_view_ratio"]].fillna(0)
    predictions = model.predict(features)
    return int((predictions == -1).sum())


def create_chart_payload(chart_type: str) -> dict | None:
    if chart_type == "genre_distribution":
        movies = load_movie_analytics()
        rows: list[str] = []
        for value in movies["genres"].dropna().astype(str):
            rows.extend([genre.strip() for genre in value.split("|") if genre.strip()])
        data = pd.Series(rows).value_counts().reset_index()
        data.columns = ["genre", "movie_count"]
        return {"type": chart_type, "title": "Top Movie Genres", "records": data.head(10).to_dict("records")}

    if chart_type == "decade_distribution":
        movies = load_movie_analytics()
        data = (
            movies["decade"]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        data.columns = ["decade", "movie_count"]
        return {"type": chart_type, "title": "Movies by Decade", "records": data.to_dict("records")}

    if chart_type == "rating_distribution":
        ratings = load_processed_csv("ratings_clean.csv")
        data = ratings["rating"].round(1).value_counts().sort_index().reset_index()
        data.columns = ["rating", "count"]
        return {"type": chart_type, "title": "Rating Distribution", "records": data.to_dict("records")}

    if chart_type == "top_channels":
        youtube = load_youtube_analytics()
        data = (
            youtube.groupby("channel_title", as_index=False)["views"]
            .sum()
            .sort_values("views", ascending=False)
            .head(10)
        )
        return {"type": chart_type, "title": "Top YouTube Channels by Views", "records": data.to_dict("records")}

    if chart_type == "likes_vs_views":
        youtube = load_youtube_analytics()
        data = youtube[["views", "likes", "channel_title"]].dropna().head(400).copy()
        return {"type": chart_type, "title": "Likes vs Views Sample", "records": data.to_dict("records")}

    return None


def render_chart_payload(payload: dict | None) -> None:
    if not payload:
        st.info("No chart data is available.")
        return

    chart_type = payload.get("type")
    df = pd.DataFrame(payload.get("records", []))
    if df.empty:
        st.info("No chart data is available.")
        return

    template = "plotly_dark" if st.session_state.get("dark_mode", True) else "plotly_white"

    if chart_type == "genre_distribution":
        figure = px.bar(df, x="genre", y="movie_count", color="movie_count", title=payload["title"], template=template)
    elif chart_type == "decade_distribution":
        figure = px.line(df, x="decade", y="movie_count", markers=True, title=payload["title"], template=template)
    elif chart_type == "rating_distribution":
        figure = px.bar(df, x="rating", y="count", color="count", title=payload["title"], template=template)
    elif chart_type == "top_channels":
        figure = px.bar(df.sort_values("views"), x="views", y="channel_title", orientation="h", color="views", title=payload["title"], template=template)
    else:
        figure = px.scatter(df, x="views", y="likes", color="channel_title", title=payload["title"], template=template)

    figure.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=380)
    st.plotly_chart(figure, use_container_width=True)


def render_insights_page() -> None:
    st.header("Insights Hub")
    st.caption("Interactive analytics inspired by the reference project, using the datasets already in StreamIQ.")

    movies = load_movie_analytics()
    ratings = load_processed_csv("ratings_clean.csv")
    youtube = load_youtube_analytics()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Movies", len(movies))
    col2.metric("Ratings", len(ratings))
    col3.metric("Trending Videos", len(youtube))
    col4.metric("Detected Anomalies", get_total_anomalies_from_data())

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        render_chart_payload(create_chart_payload("genre_distribution"))
    with row1_col2:
        render_chart_payload(create_chart_payload("decade_distribution"))

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        render_chart_payload(create_chart_payload("rating_distribution"))
    with row2_col2:
        render_chart_payload(create_chart_payload("top_channels"))

    render_chart_payload(create_chart_payload("likes_vs_views"))

    if not movies.empty:
        top_titles = (
            movies.sort_values(["avg_rating", "vote_count"], ascending=[False, False])[
                ["title", "genres", "avg_rating", "vote_count"]
            ]
            .head(10)
            .copy()
        )
        top_titles["avg_rating"] = top_titles["avg_rating"].round(2)
        st.subheader("Top Rated Titles in Current Data")
        st.dataframe(top_titles, use_container_width=True)
