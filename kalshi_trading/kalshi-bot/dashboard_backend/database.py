"""
Database connection and user management.
Supports both local mode (env vars) and production mode (PostgreSQL).
"""
import uuid
from datetime import datetime
from typing import Optional
from contextlib import contextmanager

from config import settings
from models import User, UserCreate


class LocalDatabase:
    """
    Mock database that reads users from environment variables.
    Used when API_MODE=local to avoid needing a real database.
    """

    def __init__(self):
        """Initialize local user storage from env vars."""
        self._users = {}
        self._load_users_from_env()

    def _load_users_from_env(self):
        """Load users from environment variables."""
        # User 1
        if settings.USER_1_USERNAME and settings.USER_1_PASSWORD:
            user_1_id = uuid.UUID("00000000-0000-0000-0000-000000000001")
            self._users[settings.USER_1_USERNAME] = User(
                id=user_1_id,
                username=settings.USER_1_USERNAME,
                password_hash=settings.USER_1_PASSWORD,
                kalshi_api_key=settings.USER_1_KALSHI_API_KEY or "",
                kalshi_private_key_path=settings.USER_1_KALSHI_PRIVATE_KEY_PATH,
                created_at=datetime.utcnow()
            )
            self._users[str(user_1_id)] = self._users[settings.USER_1_USERNAME]

        # User 2
        if settings.USER_2_USERNAME and settings.USER_2_PASSWORD:
            user_2_id = uuid.UUID("00000000-0000-0000-0000-000000000002")
            self._users[settings.USER_2_USERNAME] = User(
                id=user_2_id,
                username=settings.USER_2_USERNAME,
                password_hash=settings.USER_2_PASSWORD,
                kalshi_api_key=settings.USER_2_KALSHI_API_KEY or "",
                kalshi_private_key_path=settings.USER_2_KALSHI_PRIVATE_KEY_PATH,
                created_at=datetime.utcnow()
            )
            self._users[str(user_2_id)] = self._users[settings.USER_2_USERNAME]

    def initialize_schema(self):
        """No-op for local mode."""
        pass

    def create_user(self, user_data: UserCreate) -> User:
        """Not supported in local mode."""
        raise NotImplementedError("Cannot create users in local mode. Add users via env vars.")

    def get_user_by_username(self, username: str) -> Optional[User]:
        """Get user by username from env vars."""
        return self._users.get(username)

    def get_user_by_id(self, user_id: uuid.UUID) -> Optional[User]:
        """Get user by ID from env vars."""
        return self._users.get(str(user_id))

    def update_user_kalshi_credentials(
        self,
        user_id: uuid.UUID,
        kalshi_api_key: str,
        kalshi_private_key_path: Optional[str] = None
    ) -> bool:
        """Not supported in local mode."""
        raise NotImplementedError("Cannot update credentials in local mode. Update env vars.")


class Database:
    """Database connection and query manager for PostgreSQL."""

    def __init__(self, database_url: str = None):
        """Initialize database connection."""
        # Import psycopg2 only when needed (production mode)
        import psycopg2
        from psycopg2.extras import RealDictCursor
        self._psycopg2 = psycopg2
        self._RealDictCursor = RealDictCursor
        self.database_url = database_url or settings.DATABASE_URL

    @contextmanager
    def get_connection(self):
        """Context manager for database connections."""
        conn = self._psycopg2.connect(self.database_url)
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    def initialize_schema(self):
        """Create database tables if they don't exist."""
        create_users_table = """
        CREATE TABLE IF NOT EXISTS users (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            username VARCHAR(50) UNIQUE NOT NULL,
            password_hash VARCHAR(255) NOT NULL,
            kalshi_api_key VARCHAR(255) NOT NULL,
            kalshi_private_key_path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);
        """

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(create_users_table)

    def create_user(self, user_data: UserCreate) -> User:
        """Create a new user."""
        query = """
        INSERT INTO users (username, password_hash, kalshi_api_key, kalshi_private_key_path)
        VALUES (%s, %s, %s, %s)
        RETURNING id, username, password_hash, kalshi_api_key, kalshi_private_key_path, created_at;
        """

        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=self._RealDictCursor) as cur:
                cur.execute(query, (
                    user_data.username,
                    user_data.password_hash,
                    user_data.kalshi_api_key,
                    user_data.kalshi_private_key_path
                ))
                result = cur.fetchone()
                if result:
                    return User(**dict(result))
                raise ValueError("Failed to create user")

    def get_user_by_username(self, username: str) -> Optional[User]:
        """Get user by username."""
        query = """
        SELECT id, username, password_hash, kalshi_api_key, kalshi_private_key_path, created_at
        FROM users
        WHERE username = %s;
        """

        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=self._RealDictCursor) as cur:
                cur.execute(query, (username,))
                result = cur.fetchone()
                if result:
                    return User(**dict(result))
                return None

    def get_user_by_id(self, user_id: uuid.UUID) -> Optional[User]:
        """Get user by ID."""
        query = """
        SELECT id, username, password_hash, kalshi_api_key, kalshi_private_key_path, created_at
        FROM users
        WHERE id = %s;
        """

        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=self._RealDictCursor) as cur:
                cur.execute(query, (str(user_id),))
                result = cur.fetchone()
                if result:
                    return User(**dict(result))
                return None

    def update_user_kalshi_credentials(
        self,
        user_id: uuid.UUID,
        kalshi_api_key: str,
        kalshi_private_key_path: Optional[str] = None
    ) -> bool:
        """Update user's Kalshi API credentials."""
        query = """
        UPDATE users
        SET kalshi_api_key = %s, kalshi_private_key_path = %s
        WHERE id = %s;
        """

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (kalshi_api_key, kalshi_private_key_path, str(user_id)))
                return cur.rowcount > 0


def get_database():
    """Factory function to get the appropriate database instance."""
    if settings.is_local_mode:
        return LocalDatabase()
    return Database()


# Global database instance
db = get_database()
