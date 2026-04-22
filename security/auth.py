"""
JWT-based API authentication.

Tokens carry:  sub (user ID), role, iat, exp
"""

from datetime import datetime, timedelta, timezone
import jwt

from config import JWT_SECRET, JWT_ALGORITHM, JWT_EXPIRY_HOURS


def create_token(user_id: str, role: str) -> str:
    """Issue a signed JWT for the given user / role."""
    now = datetime.now(timezone.utc)
    payload = {
        'sub': user_id,
        'role': role,
        'iat': now,
        'exp': now + timedelta(hours=JWT_EXPIRY_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def verify_token(token: str) -> dict:
    """
    Decode and validate a JWT.

    Raises jwt.InvalidTokenError (or subclass) on any failure.
    Returns the decoded payload dict.
    """
    return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
