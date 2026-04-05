from __future__ import annotations

import secrets
import sqlite3
from pathlib import Path

import pandas as pd

from src.security import hash_password, is_hashed_password, verify_password
from src.settings import (
    DEFAULT_ADMIN_EMAIL,
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_ADMIN_USERNAME,
    LEGACY_USERS_DB_PATHS,
    USERS_DB_PATH,
)


def get_db_connection() -> sqlite3.Connection:
    USERS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(USERS_DB_PATH, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


def _get_column_names(connection: sqlite3.Connection, table_name: str) -> set[str]:
    rows = connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] if isinstance(row, sqlite3.Row) else row[1] for row in rows}


def _ensure_users_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'User',
            status TEXT NOT NULL DEFAULT 'Active'
        )
        """
    )

    existing_columns = _get_column_names(connection, "users")
    if "role" not in existing_columns:
        connection.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'User'")
    if "status" not in existing_columns:
        connection.execute("ALTER TABLE users ADD COLUMN status TEXT NOT NULL DEFAULT 'Active'")

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS user_sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )

    connection.commit()


def _read_legacy_users(database_path: Path) -> list[sqlite3.Row]:
    if not database_path.exists():
        return []

    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        tables = {
            row["name"]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "users" not in tables:
            return []

        columns = _get_column_names(connection, "users")
        status_select = "status" if "status" in columns else "'Active' AS status"

        return connection.execute(
            f"""
            SELECT username, email, password, role, {status_select}
            FROM users
            """
        ).fetchall()
    finally:
        connection.close()


def _merge_legacy_users() -> None:
    connection = get_db_connection()
    try:
        _ensure_users_table(connection)
        for database_path in LEGACY_USERS_DB_PATHS:
            if not database_path.exists():
                continue
            if database_path.resolve() == USERS_DB_PATH.resolve():
                continue

            for row in _read_legacy_users(database_path):
                email = str(row["email"]).strip().lower()
                if not email:
                    continue

                password_value = str(row["password"]).strip()
                if not password_value:
                    continue

                connection.execute(
                    """
                    INSERT OR IGNORE INTO users (username, email, password, role, status)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        str(row["username"]).strip() or email.split("@")[0],
                        email,
                        password_value,
                        str(row["role"]).strip() or "User",
                        str(row["status"]).strip() or "Active",
                    ),
                )

        connection.commit()
    finally:
        connection.close()


def _ensure_admin_user() -> None:
    connection = get_db_connection()
    try:
        _ensure_users_table(connection)
        existing_admin = connection.execute(
            "SELECT id FROM users WHERE role = 'Admin' LIMIT 1"
        ).fetchone()

        if existing_admin is None:
            connection.execute(
                """
                INSERT INTO users (username, email, password, role, status)
                VALUES (?, ?, ?, 'Admin', 'Active')
                """,
                (
                    DEFAULT_ADMIN_USERNAME,
                    DEFAULT_ADMIN_EMAIL.lower(),
                    hash_password(DEFAULT_ADMIN_PASSWORD),
                ),
            )
            connection.commit()
    finally:
        connection.close()


def init_users_db() -> None:
    connection = get_db_connection()
    try:
        _ensure_users_table(connection)
    finally:
        connection.close()

    _merge_legacy_users()
    _ensure_admin_user()


def register_user(username: str, email: str, password: str) -> tuple[bool, str]:
    username = username.strip()
    email = email.strip().lower()
    password = password.strip()

    if len(username) < 2:
        return False, "Username must be at least 2 characters long."
    if "@" not in email or "." not in email.split("@")[-1]:
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    connection = get_db_connection()
    try:
        connection.execute(
            """
            INSERT INTO users (username, email, password, role, status)
            VALUES (?, ?, ?, 'User', 'Active')
            """,
            (username, email, hash_password(password)),
        )
        connection.commit()
        return True, "Registration successful. You can log in now."
    except sqlite3.IntegrityError:
        return False, "That email is already registered."
    finally:
        connection.close()


def authenticate_user(email: str, password: str) -> dict | None:
    email = email.strip().lower()
    password = password.strip()

    if not email or not password:
        return None

    connection = get_db_connection()
    try:
        row = connection.execute(
            """
            SELECT id, username, email, password, role, status
            FROM users
            WHERE LOWER(email) = ?
            """,
            (email,),
        ).fetchone()

        if row is None:
            return None

        stored_password = row["password"]
        if not verify_password(password, stored_password):
            return None

        if not is_hashed_password(stored_password):
            connection.execute(
                "UPDATE users SET password = ? WHERE id = ?",
                (hash_password(password), row["id"]),
            )
            connection.commit()

        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "role": row["role"],
            "status": row["status"],
        }
    finally:
        connection.close()


def get_all_users() -> pd.DataFrame:
    connection = get_db_connection()
    try:
        return pd.read_sql_query(
            """
            SELECT id, username, email, role, status
            FROM users
            ORDER BY id
            """,
            connection,
        )
    finally:
        connection.close()


def delete_user(user_id: int) -> None:
    connection = get_db_connection()
    try:
        connection.execute(
            "DELETE FROM users WHERE id = ? AND role != 'Admin'",
            (int(user_id),),
        )
        connection.commit()
    finally:
        connection.close()


def update_user_status(user_id: int, new_status: str) -> None:
    connection = get_db_connection()
    try:
        connection.execute(
            "UPDATE users SET status = ? WHERE id = ? AND role != 'Admin'",
            (new_status, int(user_id)),
        )
        connection.commit()
    finally:
        connection.close()


def update_user_role(user_id: int, new_role: str) -> None:
    connection = get_db_connection()
    try:
        connection.execute(
            "UPDATE users SET role = ? WHERE id = ? AND role != 'Admin'",
            (new_role, int(user_id)),
        )
        connection.commit()
    finally:
        connection.close()


def get_total_users() -> int:
    connection = get_db_connection()
    try:
        row = connection.execute("SELECT COUNT(*) AS total FROM users").fetchone()
        return int(row["total"]) if row else 0
    finally:
        connection.close()


def create_user_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    connection = get_db_connection()
    try:
        connection.execute(
            "INSERT INTO user_sessions (token, user_id) VALUES (?, ?)",
            (token, int(user_id)),
        )
        connection.commit()
        return token
    finally:
        connection.close()


def get_user_by_session_token(token: str) -> dict | None:
    if not token:
        return None

    connection = get_db_connection()
    try:
        row = connection.execute(
            """
            SELECT u.id, u.username, u.email, u.role, u.status
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()

        if row is None:
            return None

        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "role": row["role"],
            "status": row["status"],
        }
    finally:
        connection.close()


def delete_user_session(token: str | None) -> None:
    if not token:
        return

    connection = get_db_connection()
    try:
        connection.execute("DELETE FROM user_sessions WHERE token = ?", (token,))
        connection.commit()
    finally:
        connection.close()
