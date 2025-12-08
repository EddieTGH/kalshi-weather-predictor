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

    async def get_client(self, user_id: UUID) -> KalshiClient:
        """
        Public method to get a Kalshi client for a specific user.
        Used by bot execution service.

        Args:
            user_id: User's UUID

        Returns:
            Initialized KalshiClient
        """
        return await self._get_client_for_user(user_id)

    async def get_active_positions(self, user_id: UUID) -> List[Dict[str, Any]]:
        """
        Get active positions for a user from Kalshi API with enriched market data.

        Args:
            user_id: User's UUID

        Returns:
            List of active positions with market data (last_price, current value, P&L)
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

                # Enrich each position with current market data
                enriched_positions = []
                for position in positions:
                    ticker = position.get("ticker")
                    if not ticker:
                        continue

                    try:
                        # Fetch current market data
                        market_data = await client.get_market(ticker)

                        # Calculate position details
                        contracts = position.get("position", 0)
                        side = "yes" if contracts > 0 else "no"
                        abs_contracts = abs(contracts)
                        market_exposure = position.get("market_exposure", 0)
                        realized_pnl = position.get("realized_pnl", 0)

                        if market_data:
                            # Get pricing data (convert from None to 0 if needed)
                            last_price = market_data.get("last_price") or 0
                            yes_ask = market_data.get("yes_ask") or 0
                            no_ask = market_data.get("no_ask") or 0

                            # Calculate average entry price
                            avg_price = market_exposure / abs_contracts if abs_contracts > 0 else 0

                            # Calculate current market value
                            current_ask = yes_ask if side == "yes" else no_ask
                            market_value = abs_contracts * current_ask

                            # Calculate total return
                            cost = market_exposure
                            payout_if_right = abs_contracts * 100  # Each contract pays $1 (100 cents) if correct
                            unrealized_pnl = market_value - cost
                            total_pnl = unrealized_pnl + realized_pnl
                            total_return_pct = (total_pnl / cost * 100) if cost > 0 else 0

                            # Add enriched data
                            enriched_position = {
                                **position,
                                "market_title": market_data.get("yes_sub_title", "") or market_data.get("no_sub_title", "") or ticker,
                                "side": side,
                                "contracts": abs_contracts,
                                "last_price": last_price,
                                "avg_price": avg_price,
                                "cost": cost,
                                "payout_if_right": payout_if_right,
                                "market_value": market_value,
                                "unrealized_pnl": unrealized_pnl,
                                "total_pnl": total_pnl,
                                "total_return_pct": total_return_pct,
                                "status": market_data.get("status", "unknown")
                            }
                            enriched_positions.append(enriched_position)
                        else:
                            # No market data available, create position with defaults
                            print(f"⚠️  No market data for {ticker}, using defaults")
                            enriched_position = {
                                **position,
                                "market_title": ticker,
                                "side": side,
                                "contracts": abs_contracts,
                                "last_price": 0,
                                "avg_price": market_exposure / abs_contracts if abs_contracts > 0 else 0,
                                "cost": market_exposure,
                                "payout_if_right": abs_contracts * 100,
                                "market_value": 0,
                                "unrealized_pnl": -market_exposure,
                                "total_pnl": realized_pnl - market_exposure,
                                "total_return_pct": 0,
                                "status": "unknown"
                            }
                            enriched_positions.append(enriched_position)
                    except Exception as e:
                        print(f"❌ Error enriching position for {ticker}: {e}")
                        import traceback
                        traceback.print_exc()
                        # Create position with safe defaults
                        contracts = position.get("position", 0)
                        abs_contracts = abs(contracts)
                        market_exposure = position.get("market_exposure", 0)
                        enriched_position = {
                            **position,
                            "market_title": ticker,
                            "side": "yes" if contracts > 0 else "no",
                            "contracts": abs_contracts,
                            "last_price": 0,
                            "avg_price": market_exposure / abs_contracts if abs_contracts > 0 else 0,
                            "cost": market_exposure,
                            "payout_if_right": abs_contracts * 100,
                            "market_value": 0,
                            "unrealized_pnl": -market_exposure,
                            "total_pnl": position.get("realized_pnl", 0) - market_exposure,
                            "total_return_pct": 0,
                            "status": "error"
                        }
                        enriched_positions.append(enriched_position)

                # Cache for 15 seconds
                cache.set(cache_key, enriched_positions, ttl=settings.KALSHI_POSITIONS_CACHE_TTL)

                return enriched_positions

        except Exception as e:
            print(f"Error fetching Kalshi positions for user {user_id}: {e}")
            return []

    async def get_resting_orders(self, user_id: UUID) -> List[Dict[str, Any]]:
        """
        Get resting (unfilled) orders for a user from Kalshi API with enriched market data.

        Args:
            user_id: User's UUID

        Returns:
            List of resting orders with market data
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

                # Enrich each order with current market data
                enriched_orders = []
                for order in orders:
                    ticker = order.get("ticker")
                    if not ticker:
                        continue

                    try:
                        # Get order details
                        side = order.get("side", "yes")
                        action = order.get("action", "buy")
                        count = order.get("remaining_count") or order.get("count", 0)

                        # Get order price
                        order_price = order.get("yes_price") or order.get("no_price", 0)

                        # Fetch current market data
                        market_data = await client.get_market(ticker)

                        if market_data:
                            # Get current market pricing (convert None to 0)
                            last_price = market_data.get("last_price") or 0
                            yes_bid = market_data.get("yes_bid") or 0
                            yes_ask = market_data.get("yes_ask") or 0
                            no_bid = market_data.get("no_bid") or 0
                            no_ask = market_data.get("no_ask") or 0

                            # Calculate potential cost/value
                            total_cost = count * order_price

                            # Add enriched data
                            enriched_order = {
                                **order,
                                "market_title": market_data.get("yes_sub_title", "") or market_data.get("no_sub_title", "") or ticker,
                                "last_price": last_price,
                                "yes_bid": yes_bid,
                                "yes_ask": yes_ask,
                                "no_bid": no_bid,
                                "no_ask": no_ask,
                                "order_price": order_price,
                                "total_cost": total_cost,
                                "status": market_data.get("status", "unknown")
                            }
                            enriched_orders.append(enriched_order)
                        else:
                            # No market data available
                            print(f"⚠️  No market data for order {ticker}, using defaults")
                            enriched_order = {
                                **order,
                                "market_title": ticker,
                                "last_price": 0,
                                "yes_bid": 0,
                                "yes_ask": 0,
                                "no_bid": 0,
                                "no_ask": 0,
                                "order_price": order_price,
                                "total_cost": count * order_price,
                                "status": "unknown"
                            }
                            enriched_orders.append(enriched_order)
                    except Exception as e:
                        print(f"❌ Error enriching order for {ticker}: {e}")
                        import traceback
                        traceback.print_exc()
                        # Create order with safe defaults
                        side = order.get("side", "yes")
                        count = order.get("remaining_count") or order.get("count", 0)
                        order_price = order.get("yes_price") or order.get("no_price", 0)
                        enriched_order = {
                            **order,
                            "market_title": ticker,
                            "last_price": 0,
                            "yes_bid": 0,
                            "yes_ask": 0,
                            "no_bid": 0,
                            "no_ask": 0,
                            "order_price": order_price,
                            "total_cost": count * order_price,
                            "status": "error"
                        }
                        enriched_orders.append(enriched_order)

                # Cache for 15 seconds
                cache.set(cache_key, enriched_orders, ttl=settings.KALSHI_POSITIONS_CACHE_TTL)

                return enriched_orders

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
