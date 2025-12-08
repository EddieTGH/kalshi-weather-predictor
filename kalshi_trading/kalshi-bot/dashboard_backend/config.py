"""
Configuration management for the dashboard backend.
"""
import os
from typing import List, Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Settings:
    """Application settings loaded from environment variables."""

    # API Mode: "local" = use env vars for users, "production" = use database
    API_MODE: str = os.getenv("API_MODE", "local")

    # Database (only used in production mode)
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql://localhost:5432/weather_bot_dashboard"
    )

    # JWT Settings
    JWT_SECRET: str = os.getenv("JWT_SECRET", "your-secret-key-change-in-production")
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
    JWT_EXPIRATION_HOURS: int = int(os.getenv("JWT_EXPIRATION_HOURS", "24"))

    # CORS
    CORS_ORIGINS: List[str] = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://localhost:3001"
    ).split(",")

    # File paths (relative to project root)
    PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    FRONTEND_DATA_DIR: str = os.path.join(PROJECT_ROOT, "frontend_data")
    BOT_DATA_DIR: str = os.path.join(PROJECT_ROOT, "data")
    BOT_LOGS_DIR: str = os.path.join(PROJECT_ROOT, "logs")

    # Cache TTLs (in seconds)
    FILE_CACHE_CHECK_INTERVAL: int = 5  # Check file mtime every 5 seconds
    NWS_CACHE_TTL: int = 60  # 1 minute
    KALSHI_POSITIONS_CACHE_TTL: int = 15  # 15 seconds
    KALSHI_PNL_CACHE_TTL: int = 300  # 5 minutes

    # Bcrypt
    BCRYPT_SALT_ROUNDS: int = 12

    # =========================================================================
    # Local Mode User Credentials (only used when API_MODE=local)
    # =========================================================================
    # User 1
    USER_1_USERNAME: Optional[str] = os.getenv("USER_1_USERNAME")
    USER_1_PASSWORD: Optional[str] = os.getenv("USER_1_PASSWORD")
    USER_1_KALSHI_API_KEY: Optional[str] = os.getenv("USER_1_KALSHI_API_KEY")
    USER_1_KALSHI_PRIVATE_KEY_PATH: Optional[str] = os.getenv("USER_1_KALSHI_PRIVATE_KEY_PATH")

    # User 2
    USER_2_USERNAME: Optional[str] = os.getenv("USER_2_USERNAME")
    USER_2_PASSWORD: Optional[str] = os.getenv("USER_2_PASSWORD")
    USER_2_KALSHI_API_KEY: Optional[str] = os.getenv("USER_2_KALSHI_API_KEY")
    USER_2_KALSHI_PRIVATE_KEY_PATH: Optional[str] = os.getenv("USER_2_KALSHI_PRIVATE_KEY_PATH")

    @property
    def is_local_mode(self) -> bool:
        """Check if running in local mode (no database)."""
        return self.API_MODE.lower() == "local"


settings = Settings()
