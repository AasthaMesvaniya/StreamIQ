from __future__ import annotations

import re

import requests
import streamlit as st

from src.app.insights_features import (
    create_chart_payload,
    get_available_genres,
    load_movie_analytics,
    render_chart_payload,
)
from src.settings import API_URL


GENRE_ALIASES = {
    "sci fi": "Sci-Fi",
    "scifi": "Sci-Fi",
    "science fiction": "Sci-Fi",
    "romcom": "Romance",
    "rom com": "Romance",
    "kids": "Children",
    "children": "Children",
}
MOOD_GENRE_MAP = {
    "mind bending": ["Sci-Fi", "Thriller", "Mystery"],
    "emotional": ["Drama", "Romance"],
    "funny": ["Comedy"],
    "dark": ["Thriller", "Crime"],
    "family": ["Animation", "Children"],
    "adventure": ["Adventure", "Action"],
    "scary": ["Horror", "Thriller"],
    "feel good": ["Comedy", "Romance"],
}


def normalize_api_url(value: str) -> str:
    cleaned = str(value or "").strip().strip('"').strip("'")
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    return cleaned.rstrip("/")


def get_api_candidates() -> list[str]:
    candidates: list[str] = []
    for value in (
        API_URL,
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8001",
        "http://localhost:8000",
        "http://localhost:8001",
    ):
        normalized = normalize_api_url(value)
        if normalized and normalized not in candidates:
            candidates.append(normalized)
    return candidates


def safe_json(response: requests.Response) -> dict:
    try:
        return response.json()
    except Exception:
        return {"detail": response.text}


def api_request(method: str, path: str, **kwargs) -> requests.Response:
    cleaned_path = path if path.startswith("/") else f"/{path}"
    last_exception: Exception | None = None
    for base_url in get_api_candidates():
        try:
            return requests.request(method, f"{base_url}{cleaned_path}", timeout=10, **kwargs)
        except Exception as exc:
            last_exception = exc
    if last_exception is not None:
        raise last_exception
    raise RuntimeError("No backend is available.")


def build_help_text() -> str:
    return (
        "I can help with these StreamIQ tasks:\n"
        "- recommend movies by genre, mood, or decade\n"
        "- analyze review sentiment\n"
        "- predict popularity for a movie concept\n"
        "- detect engagement anomalies\n"
        "- show analytics charts from the current datasets\n\n"
        "Try prompts like:\n"
        "- Recommend 5 mind-bending sci-fi movies from the 1990s\n"
        "- Analyze sentiment: This movie was a masterpiece\n"
        "- Show me a chart of movie genres\n"
        "- Predict popularity for a comedy from 2021 with rating 4.2"
    )


def extract_requested_count(query: str, default: int = 5) -> int:
    match = re.search(r"\b(\d{1,2})\b", query)
    if not match:
        return default
    return max(3, min(int(match.group(1)), 12))


def extract_decade_range(query: str) -> tuple[int, int, str] | None:
    match = re.search(r"\b(19|20)\d0s\b", query.lower())
    if not match:
        return None
    start = int(match.group(0)[:4])
    return start, start + 9, f"{start}s"


def extract_genre_from_text(query: str) -> str | None:
    lowered = query.lower()
    for alias, genre in GENRE_ALIASES.items():
        if alias in lowered:
            return genre
    for genre in get_available_genres():
        if genre.lower() in lowered:
            return genre
    for mood, mapped in MOOD_GENRE_MAP.items():
        if mood in lowered:
            return mapped[0]
    return None


def extract_title_candidate(query: str) -> str | None:
    lowered = query.lower().strip()

    quoted_match = re.search(r'"([^"]+)"|\'([^\']+)\'', query)
    if quoted_match:
        return next(group for group in quoted_match.groups() if group).strip()

    patterns = [
        r"(?:recommend|suggest)(?:\s+me)?(?:\s+movies?)?(?:\s+like|\s+similar to|\s+for)?\s+(.+)",
        r"(?:give|show)\s+(?:me\s+)?(?:recommendation|recommendations)\s+(?:for|like)\s+(.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            candidate = match.group(1).strip(" .?!,:;")
            break
    else:
        candidate = ""

    if not candidate:
        return None

    blockers = {
        "movie",
        "movies",
        "film",
        "films",
        "action",
        "comedy",
        "drama",
        "romance",
        "thriller",
        "horror",
        "sci-fi",
        "scifi",
    }
    words = [word for word in re.findall(r"[a-zA-Z0-9']+", candidate) if word not in blockers]
    if not words:
        return None

    return " ".join(words).strip()


def get_recommendation_titles(query: str) -> tuple[list[str], str]:
    movies = load_movie_analytics()
    if movies.empty:
        return [], "Movie dataset is not available."

    count = extract_requested_count(query)
    decade = extract_decade_range(query)
    genre = extract_genre_from_text(query)

    filtered = movies.copy()
    if genre:
        filtered = filtered[filtered["genres"].str.contains(re.escape(genre), case=False, na=False)]
    if decade:
        start, end, label = decade
        filtered = filtered[(filtered["year"] >= start) & (filtered["year"] <= end)]
    else:
        label = None

    higher_signal = filtered[filtered["vote_count"] >= 20]
    if not higher_signal.empty:
        filtered = higher_signal

    filtered = filtered.sort_values(["avg_rating", "vote_count"], ascending=[False, False])
    titles = filtered["title"].dropna().drop_duplicates().head(count).tolist()

    descriptors = [value for value in [genre, label] if value]
    descriptor_text = " and ".join(descriptors) if descriptors else "your request"
    if not titles:
        fallback = movies.sort_values(["avg_rating", "vote_count"], ascending=[False, False])
        titles = fallback["title"].dropna().drop_duplicates().head(count).tolist()
        return titles, f"I could not find an exact filter match, so I picked strong alternatives close to {descriptor_text}."
    return titles, f"Here are {len(titles)} picks based on {descriptor_text}."


def parse_popularity_inputs(query: str) -> tuple[int, float, str]:
    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", query)
    rating_match = re.search(r"(?:rating|rated)\s*[:=]?\s*(\d(?:\.\d)?)", query.lower())
    if rating_match is None:
        rating_match = re.search(r"\b(\d(?:\.\d)?)\s*/\s*5\b", query)

    year = int(year_match.group(1)) if year_match else 2020
    rating = float(rating_match.group(1)) if rating_match else 4.0
    genre = extract_genre_from_text(query) or "Drama"
    return year, rating, genre


def parse_anomaly_inputs(query: str) -> tuple[float, float] | None:
    numbers = re.findall(r"\d*\.?\d+", query)
    if len(numbers) < 2:
        return None
    like_ratio = float(numbers[0])
    comment_ratio = float(numbers[1])
    if like_ratio > 1:
        like_ratio /= 100
    if comment_ratio > 1:
        comment_ratio /= 100
    return like_ratio, comment_ratio


def extract_review_text(query: str) -> str:
    if ":" in query:
        head, tail = query.split(":", 1)
        if any(word in head.lower() for word in ["sentiment", "review", "nlp", "analyze"]):
            return tail.strip()
    return query.strip()


def generate_assistant_response(query: str) -> tuple[str, dict | None]:
    lowered = query.lower().strip()
    if not lowered:
        return "Please type a prompt so I can help.", None
    if any(word in lowered for word in ["help", "what can you do", "capabilities"]):
        return build_help_text(), None
    if any(word in lowered for word in ["summary", "viva", "about this project", "summarize project"]):
        return (
            "StreamIQ is an entertainment analytics platform built with Streamlit, FastAPI, and local ML models. "
            "It combines movie search, recommendations, review sentiment analysis, popularity prediction, "
            "engagement anomaly detection, and interactive insights in one application.",
            None,
        )
    if any(word in lowered for word in ["chart", "graph", "plot", "analytics", "insight", "visual"]):
        if "genre" in lowered:
            return "Here is a genre distribution chart from the movie dataset.", create_chart_payload("genre_distribution")
        if "rating" in lowered:
            return "Here is the rating distribution from the ratings dataset.", create_chart_payload("rating_distribution")
        if "decade" in lowered or "year" in lowered:
            return "Here is the movie distribution by decade.", create_chart_payload("decade_distribution")
        if "channel" in lowered or "youtube" in lowered:
            return "Here are the top YouTube channels by total views.", create_chart_payload("top_channels")
        if "likes" in lowered and "views" in lowered:
            return "Here is a likes-versus-views sample from the YouTube dataset.", create_chart_payload("likes_vs_views")
        return "I can show charts for genres, ratings, decades, top channels, and likes versus views.", None
    if any(word in lowered for word in ["recommend", "suggest"]):
        title_candidate = extract_title_candidate(query)
        if title_candidate and not extract_genre_from_text(query) and not extract_decade_range(query):
            try:
                response = api_request("GET", "/recommend", params={"movie": title_candidate})
                data = safe_json(response)
                recommendations = data.get("recommendations", []) if response.status_code == 200 else []
                if recommendations:
                    return (
                        f"Recommendations similar to {title_candidate.title()}:\n\n"
                        + "\n".join([f"- {title}" for title in recommendations]),
                        None,
                    )
            except Exception:
                pass

        titles, intro = get_recommendation_titles(query)
        return f"{intro}\n\n" + "\n".join([f"- {title}" for title in titles]), None
    if any(word in lowered for word in ["sentiment", "review", "deep nlp", "analyze this"]):
        review_text = extract_review_text(query)
        if len(review_text.split()) < 3:
            return "Please paste a short review sentence so I can analyze its sentiment.", None
        try:
            response = api_request("POST", "/predict_sentiment", json={"text": review_text})
            data = safe_json(response)
            if response.status_code != 200:
                return f"Sentiment analysis failed: {data.get('detail', 'Unknown error')}", None
            return (
                f"Sentiment: {data.get('sentiment', 'Unknown')}\n"
                f"Confidence: {data.get('confidence', 'Unavailable')}\n"
                f"Confidence score: {data.get('confidence_score', 'N/A')}",
                None,
            )
        except Exception as exc:
            return f"I could not reach the sentiment service: {exc}", None
    if "popularity" in lowered:
        year, rating, genre = parse_popularity_inputs(query)
        try:
            response = api_request("POST", "/predict_popularity", json={"features": {"release_year": year, "avg_rating": rating, "genre": genre}})
            data = safe_json(response)
            if response.status_code != 200:
                return f"Popularity prediction failed: {data.get('detail', 'Unknown error')}", None
            return (
                f"Popularity estimate for a {genre} movie from {year} with rating {rating}:\n"
                f"- engagement proxy: {data.get('predicted_engagement', 0)}\n"
                f"- popularity score: {data.get('popularity_score', 0)} / 100",
                None,
            )
        except Exception as exc:
            return f"I could not reach the popularity service: {exc}", None
    if "anomaly" in lowered or ("ratio" in lowered and ("like" in lowered or "comment" in lowered)):
        ratios = parse_anomaly_inputs(query)
        if ratios is None:
            return "Use a prompt like: Detect anomaly for like ratio 0.02 and comment ratio 0.001", None
        like_ratio, comment_ratio = ratios
        try:
            response = api_request("POST", "/detect_anomaly", json={"like_view_ratio": like_ratio, "comments_view_ratio": comment_ratio})
            data = safe_json(response)
            if response.status_code != 200:
                return f"Anomaly detection failed: {data.get('detail', 'Unknown error')}", None
            status_text = "Anomaly detected" if data.get("is_anomaly") else "Normal activity"
            return f"{status_text}\n- prediction: {data.get('prediction')}\n- anomaly score: {data.get('anomaly_score', 0):.6f}", None
        except Exception as exc:
            return f"I could not reach the anomaly service: {exc}", None
    return build_help_text(), None


def render_smart_assistant_page() -> None:
    st.header("Smart Assistant")
    st.caption("A chat-style helper inspired by your reference project, adapted to StreamIQ's real features.")

    if st.button("Clear Assistant Chat"):
        st.session_state.assistant_messages = [st.session_state.assistant_messages[0]]
        st.rerun()

    for message in st.session_state.assistant_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("payload"):
                render_chart_payload(message["payload"])

    prompt = st.chat_input("Ask StreamIQ anything...")
    if prompt:
        st.session_state.assistant_messages.append({"role": "user", "content": prompt})
        content, payload = generate_assistant_response(prompt)
        st.session_state.assistant_messages.append({"role": "assistant", "content": content, "payload": payload})
        st.rerun()
