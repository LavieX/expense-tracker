"""User accounts for the Budget web app (stdlib scrypt password hashing)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import sqlite3

from expense_tracker import db

_N, _R, _P = 2**14, 8, 1


def hash_password(password: str) -> str:
    """Hash a password with scrypt and a random salt.

    Args:
        password: Plain-text password.

    Returns:
        ``scrypt$<salt b64>$<hash b64>``.
    """
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(digest).decode()


def verify_password(password: str, stored: str) -> bool:
    """Check a password against a stored hash in constant time.

    Args:
        password: Candidate password.
        stored: Value produced by :func:`hash_password`.

    Returns:
        True if the password matches.
    """
    try:
        scheme, salt_b64, digest_b64 = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    salt = base64.b64decode(salt_b64)
    expected = base64.b64decode(digest_b64)
    actual = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=len(expected))
    return hmac.compare_digest(actual, expected)


def create_user(conn: sqlite3.Connection, username: str, display_name: str, password: str) -> None:
    """Create a user, or reset the password and name of an existing one.

    Args:
        conn: Open connection.
        username: Login name (case-insensitive; stored lowercase).
        display_name: Name shown in the UI and audit log.
        password: Plain-text password (minimum 8 characters).

    Raises:
        ValueError: If the password is too short or the username is empty.
    """
    username = username.strip().lower()
    if not username:
        raise ValueError("username is required")
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    with conn:
        conn.execute(
            "INSERT INTO users (username, display_name, password_hash, created_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(username) DO UPDATE SET "
            "display_name = excluded.display_name, password_hash = excluded.password_hash",
            (username, display_name, hash_password(password), db.now_iso()),
        )


def authenticate(conn: sqlite3.Connection, username: str, password: str) -> sqlite3.Row | None:
    """Return the user row if the credentials are valid, else None."""
    row = conn.execute(
        "SELECT * FROM users WHERE username = ?", (username.strip().lower(),)
    ).fetchone()
    if row is None:
        # Spend comparable time so unknown usernames are not distinguishable.
        verify_password(password, hash_password("timing-equalizer"))
        return None
    return row if verify_password(password, row["password_hash"]) else None
