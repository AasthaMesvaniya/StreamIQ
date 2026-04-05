from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import HTTPException

from src.api.main import (
    AnomalyInput,
    PopularityRequest,
    SentimentRequest,
    detect_anomaly,
    healthcheck,
    predict_popularity,
    predict_sentiment,
    recommend,
)
from src.app.user_store import authenticate_user, init_users_db, register_user
from src.settings import USERS_DB_PATH


def expect(label: str, fn) -> None:
    try:
        result = fn()
        print(f"[PASS] {label}: {result}")
    except HTTPException as exc:
        raise RuntimeError(f"{label} failed with HTTP {exc.status_code}: {exc.detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"{label} failed: {exc}") from exc


def cleanup_smoke_user() -> None:
    connection = sqlite3.connect(USERS_DB_PATH)
    try:
        connection.execute(
            "DELETE FROM users WHERE email = ?",
            ("smoke-test@streamiq.local",),
        )
        connection.commit()
    finally:
        connection.close()


def main() -> None:
    init_users_db()
    register_user("Smoke Test User", "smoke-test@streamiq.local", "Smoke123")

    try:
        expect("healthcheck", healthcheck)
        expect("sentiment", lambda: predict_sentiment(SentimentRequest(text="This movie was excellent.")))
        expect(
            "popularity",
            lambda: predict_popularity(
                PopularityRequest(features={"release_year": 2020, "avg_rating": 4.1, "genre": "Drama"})
            ),
        )
        expect(
            "anomaly",
            lambda: detect_anomaly(AnomalyInput(like_view_ratio=0.02, comments_view_ratio=0.001)),
        )
        expect("recommendation", lambda: recommend("Toy Story"))
        expect(
            "user authentication",
            lambda: authenticate_user("smoke-test@streamiq.local", "Smoke123"),
        )
        print("\nSmoke test completed successfully.")
    finally:
        cleanup_smoke_user()


if __name__ == "__main__":
    main()
