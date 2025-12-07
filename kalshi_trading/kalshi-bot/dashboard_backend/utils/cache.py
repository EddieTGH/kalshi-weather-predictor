"""
Simple in-memory cache with TTL support.
"""
import time
from typing import Any, Optional, Dict, Tuple
from threading import Lock


class SimpleCache:
    """Thread-safe in-memory cache with TTL."""

    def __init__(self):
        """Initialize cache."""
        self._cache: Dict[str, Tuple[Any, float]] = {}
        self._lock = Lock()

    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache if not expired.

        Args:
            key: Cache key

        Returns:
            Cached value if exists and not expired, None otherwise
        """
        with self._lock:
            if key not in self._cache:
                return None

            value, expiry_time = self._cache[key]

            if time.time() > expiry_time:
                # Expired, remove from cache
                del self._cache[key]
                return None

            return value

    def set(self, key: str, value: Any, ttl: int):
        """
        Set value in cache with TTL.

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds
        """
        with self._lock:
            expiry_time = time.time() + ttl
            self._cache[key] = (value, expiry_time)

    def delete(self, key: str):
        """
        Delete value from cache.

        Args:
            key: Cache key
        """
        with self._lock:
            if key in self._cache:
                del self._cache[key]

    def clear(self):
        """Clear all cached values."""
        with self._lock:
            self._cache.clear()

    def cleanup_expired(self):
        """Remove all expired entries from cache."""
        with self._lock:
            current_time = time.time()
            expired_keys = [
                key for key, (_, expiry_time) in self._cache.items()
                if current_time > expiry_time
            ]
            for key in expired_keys:
                del self._cache[key]


# Global cache instance
cache = SimpleCache()
