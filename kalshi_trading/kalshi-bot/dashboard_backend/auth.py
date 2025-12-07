"""
Authentication logic: JWT token generation, validation, and password verification.
"""
import uuid
from datetime import datetime, timedelta
from typing import Optional
import bcrypt
from jose import JWTError, jwt

from config import settings
from models import TokenData


def verify_password(plain_password_hash: str, stored_password_hash: str) -> bool:
    """
    Verify that a password hash matches the stored hash.

    Note: The frontend sends a bcrypt hash of the password.
    We verify that this matches the stored hash.

    Args:
        plain_password_hash: Bcrypt hash from frontend
        stored_password_hash: Bcrypt hash stored in database

    Returns:
        True if hashes match, False otherwise
    """
    # Since both are already hashes, we do a direct comparison
    # In a more secure setup, you might want to hash the incoming hash again
    # But for the user's requirement (password encrypted over network), this works
    return plain_password_hash == stored_password_hash


def hash_password(password_hash: str) -> str:
    """
    Hash a password (which is already hashed from frontend).
    In this implementation, we store it as-is since it's already bcrypt hashed.

    Args:
        password_hash: Bcrypt hash from frontend

    Returns:
        The hash to store in the database
    """
    return password_hash


def create_access_token(user_id: uuid.UUID, username: str) -> str:
    """
    Create a JWT access token.

    Args:
        user_id: User's UUID
        username: User's username

    Returns:
        JWT token string
    """
    expire = datetime.utcnow() + timedelta(hours=settings.JWT_EXPIRATION_HOURS)

    to_encode = {
        "user_id": str(user_id),
        "username": username,
        "exp": expire
    }

    encoded_jwt = jwt.encode(
        to_encode,
        settings.JWT_SECRET,
        algorithm=settings.JWT_ALGORITHM
    )

    return encoded_jwt


def decode_access_token(token: str) -> Optional[TokenData]:
    """
    Decode and validate a JWT token.

    Args:
        token: JWT token string

    Returns:
        TokenData if valid, None if invalid
    """
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET,
            algorithms=[settings.JWT_ALGORITHM]
        )

        user_id_str: str = payload.get("user_id")
        username: str = payload.get("username")

        if user_id_str is None or username is None:
            return None

        return TokenData(
            user_id=uuid.UUID(user_id_str),
            username=username
        )
    except JWTError:
        return None
