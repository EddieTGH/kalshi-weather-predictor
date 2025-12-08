"""
Service for interacting with Kalshi API using user-specific credentials.
"""
import sys
import os
from typing import List, Dict, Any, Optional
from uuid import UUID

# Add parent directories to path to import Kalshi client
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from src.api.client import KalshiClient
from src.api.auth import KalshiAuth
from utils.cache import cache
from config import settings
from database import db


class KalshiService:
    """Service for interacting with Kalshi API on behalf of users."""

    def __init__(self):
        """Initialize Kalshi service."""
        # Production elections API (same as bot uses)
        self.base_url = os.getenv("KALSHI_BASE_URL", "https://api.elections.kalshi.com/trade-api/v2")

    async def _get_client_for_user(self, user_id: UUID) -> KalshiClient:
        """
        Create a Kalshi client for a specific user.

        Args:
            user_id: User's UUID

        Returns:
            Initialized KalshiClient

        Raises:
            ValueError: If user not found or credentials missing
        """
        # Get user from database
        user = db.get_user_by_id(user_id)

        if not user:
            raise ValueError(f"User not found: {user_id}")

        if not user.kalshi_api_key or not user.kalshi_private_key_path:
            raise ValueError(f"User {user.username} missing Kalshi API credentials")

        # Create auth instance
        auth = KalshiAuth(
            key_id=user.kalshi_api_key,
            private_key_path=user.kalshi_private_key_path
        )

        # Create and return client
        return KalshiClient(auth=auth, base_url=self.base_url)

    async def get_active_positions(self, user_id: UUID) -> List[Dict[str, Any]]:
        """
        Get active positions for a user from Kalshi API.

        Args:
            user_id: User's UUID

        Returns:
            List of active positions
        """
        cache_key = f"kalshi_positions_{user_id}"

        # Try cache first
        cached_data = cache.get(cache_key)
        if cached_data is not None:
            return cached_data

        # Fetch from Kalshi API
        try:
            async with await self._get_client_for_user(user_id) as client:
                response = await client.get_positions()

                positions = response.get("market_positions", [])

                # Cache for 15 seconds
                cache.set(cache_key, positions, ttl=settings.KALSHI_POSITIONS_CACHE_TTL)

                return positions

        except Exception as e:
            print(f"Error fetching Kalshi positions for user {user_id}: {e}")
            return []

    async def get_resting_orders(self, user_id: UUID) -> List[Dict[str, Any]]:
        """
        Get resting (unfilled) orders for a user from Kalshi API.

        Args:
            user_id: User's UUID

        Returns:
            List of resting orders
        """
        cache_key = f"kalshi_resting_orders_{user_id}"

        # Try cache first
        cached_data = cache.get(cache_key)
        if cached_data is not None:
            return cached_data

        # Fetch from Kalshi API
        try:
            async with await self._get_client_for_user(user_id) as client:
                response = await client.get_orders(status="resting")

                orders = response.get("orders", [])

                # Cache for 15 seconds
                cache.set(cache_key, orders, ttl=settings.KALSHI_POSITIONS_CACHE_TTL)

                return orders

        except Exception as e:
            print(f"Error fetching Kalshi resting orders for user {user_id}: {e}")
            return []

    async def get_balance(self, user_id: UUID) -> Optional[Dict[str, Any]]:
        """
        Get account balance for a user from Kalshi API.

        Args:
            user_id: User's UUID

        Returns:
            Balance information
        """
        cache_key = f"kalshi_balance_{user_id}"

        # Try cache first (longer TTL for balance)
        cached_data = cache.get(cache_key)
        if cached_data is not None:
            return cached_data

        # Fetch from Kalshi API
        try:
            async with await self._get_client_for_user(user_id) as client:
                balance = await client.get_balance()

                # Cache for 60 seconds
                cache.set(cache_key, balance, ttl=60)

                return balance

        except Exception as e:
            print(f"Error fetching Kalshi balance for user {user_id}: {e}")
            return None

    async def get_fills(
        self,
        user_id: UUID,
        ticker: Optional[str] = None,
        min_ts: Optional[int] = None,
        max_ts: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get order fills for a user from Kalshi API.

        Args:
            user_id: User's UUID
            ticker: Filter by ticker (optional)
            min_ts: Minimum timestamp in milliseconds (optional)
            max_ts: Maximum timestamp in milliseconds (optional)

        Returns:
            List of fills
        """
        # Don't cache fills as they change frequently
        try:
            async with await self._get_client_for_user(user_id) as client:
                # Note: Kalshi client may need a get_fills method
                # For now, we'll use get_orders with status="executed"
                response = await client.get_orders(status="executed")
                fills = response.get("orders", [])

                # Filter by ticker if provided
                if ticker:
                    fills = [f for f in fills if f.get("ticker") == ticker]

                # Filter by timestamp if provided
                if min_ts:
                    fills = [f for f in fills if f.get("created_ts", 0) * 1000 >= min_ts]
                if max_ts:
                    fills = [f for f in fills if f.get("created_ts", 0) * 1000 <= max_ts]

                return fills

        except Exception as e:
            print(f"Error fetching Kalshi fills for user {user_id}: {e}")
            return []


# Global Kalshi service instance
kalshi_service = KalshiService()
