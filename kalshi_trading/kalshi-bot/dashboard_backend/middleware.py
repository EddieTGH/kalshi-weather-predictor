"""
Middleware for CORS and authentication.
"""
from fastapi import Request, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Callable

from config import settings
from auth import decode_access_token
from database import db


def add_cors_middleware(app):
    """
    Add CORS middleware to FastAPI app.

    Args:
        app: FastAPI application instance
    """
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


async def get_current_user_from_token(request: Request):
    """
    Extract and validate JWT token from Authorization header.

    Args:
        request: FastAPI request object

    Returns:
        User object if token is valid

    Raises:
        HTTPException: If token is invalid or missing
    """
    # Get Authorization header
    auth_header = request.headers.get("Authorization")

    if not auth_header:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Extract token (format: "Bearer <token>")
    parts = auth_header.split()

    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = parts[1]

    # Decode token
    token_data = decode_access_token(token)

    if token_data is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Get user from database
    user = db.get_user_by_id(token_data.user_id)

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


class AuthMiddleware:
    """Middleware to protect routes with JWT authentication."""

    def __init__(self, app: Callable):
        """Initialize middleware."""
        self.app = app

    async def __call__(self, scope, receive, send):
        """Process request through middleware."""
        # Only process HTTP requests
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Skip auth for certain paths
        path = scope["path"]
        skip_auth_paths = ["/auth/login", "/auth/logout", "/docs", "/redoc", "/openapi.json", "/"]

        if any(path.startswith(skip_path) for skip_path in skip_auth_paths):
            await self.app(scope, receive, send)
            return

        # For protected paths, validate token
        # Note: We handle auth in route dependencies instead for better error handling
        await self.app(scope, receive, send)
