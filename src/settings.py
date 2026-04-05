from __future__ import annotations

import os
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
USERS_DB_PATH = PROJECT_ROOT / "users.db"
LEGACY_USERS_DB_PATHS = [PROJECT_ROOT / "src" / "app" / "users.db"]

API_URL = os.getenv("STREAMIQ_API_URL", "http://127.0.0.1:8000")

EMAIL_SENDER = (
    os.getenv("STREAMIQ_SENDER_EMAIL")
    or os.getenv("SENDER_EMAIL")
    or ""
)
EMAIL_APP_PASSWORD = (
    os.getenv("STREAMIQ_SENDER_APP_PASSWORD")
    or os.getenv("SENDER_APP_PASSWORD")
    or ""
)
EMAIL_SMTP_HOST = os.getenv("STREAMIQ_SMTP_HOST", "smtp.gmail.com")
EMAIL_SMTP_PORT = int(os.getenv("STREAMIQ_SMTP_PORT", "587"))

DEFAULT_ADMIN_USERNAME = os.getenv("STREAMIQ_ADMIN_USERNAME", "StreamIQ Admin")
DEFAULT_ADMIN_EMAIL = os.getenv("STREAMIQ_ADMIN_EMAIL", "admin@streamiq.local")
DEFAULT_ADMIN_PASSWORD = os.getenv("STREAMIQ_ADMIN_PASSWORD", "Admin@123")
