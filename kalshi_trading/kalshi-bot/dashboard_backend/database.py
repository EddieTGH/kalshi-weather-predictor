"""
Database connection and user management.
"""
import uuid
from datetime import datetime
from typing import Optional
import psycopg2
from psycopg2.extras import RealDictCursor
from contextlib import contextmanager

from config import settings
from models import User, UserCreate


class Database:
    """Database connection and query manager."""

    def __init__(self, database_url: str = None):
        """Initialize database connection."""
        self.database_url = database_url or settings.DATABASE_URL

    @contextmanager
    def get_connection(self):
        """Context manager for database connections."""
        conn = psycopg2.connect(self.database_url)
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
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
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
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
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
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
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


# Global database instance
db = Database()
