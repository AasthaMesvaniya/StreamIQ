from __future__ import annotations

import base64
import hashlib
import hmac
import os


SCHEME = "pbkdf2_sha256"
ITERATIONS = 260_000


def hash_password(password: str, *, salt: str | None = None) -> str:
    if not password:
        raise ValueError("Password cannot be empty.")

    password_bytes = password.encode("utf-8")
    salt_text = salt or base64.urlsafe_b64encode(os.urandom(16)).decode("ascii").rstrip("=")
    salt_bytes = salt_text.encode("utf-8")
    digest = hashlib.pbkdf2_hmac("sha256", password_bytes, salt_bytes, ITERATIONS)
    digest_text = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return f"{SCHEME}${ITERATIONS}${salt_text}${digest_text}"


def is_hashed_password(value: str | None) -> bool:
    return bool(value and value.startswith(f"{SCHEME}$"))


def verify_password(password: str, stored_value: str | None) -> bool:
    if not password or not stored_value:
        return False

    if not is_hashed_password(stored_value):
        return hmac.compare_digest(password, stored_value)

    try:
        _, iterations_text, salt_text, digest_text = stored_value.split("$", 3)
        iterations = int(iterations_text)
    except (TypeError, ValueError):
        return False

    password_bytes = password.encode("utf-8")
    salt_bytes = salt_text.encode("utf-8")
    expected_digest = hashlib.pbkdf2_hmac("sha256", password_bytes, salt_bytes, iterations)
    expected_text = base64.urlsafe_b64encode(expected_digest).decode("ascii").rstrip("=")
    return hmac.compare_digest(expected_text, digest_text)
