"""
Service for calculating P&L from Kalshi API fills and positions.
"""
from typing import Dict, Any, List
from datetime import datetime, timedelta
from uuid import UUID

from services.kalshi_service import kalshi_service
from utils.cache import cache
from config import settings


class PnLService:
    """Service for calculating profit and loss."""

    def __init__(self):
        """Initialize P&L service."""
        pass

    async def calculate_pnl_summary(self, user_id: UUID) -> Dict[str, Any]:
        """
        Calculate total P&L summary for a user.

        Args:
            user_id: User's UUID

        Returns:
            Dictionary with P&L metrics:
                - total_pnl_cents: Total realized + unrealized P&L in cents
                - realized_pnl_cents: Total realized P&L from closed positions
                - unrealized_pnl_cents: Total unrealized P&L from open positions
                - total_trades: Number of completed trades
                - winning_trades: Number of profitable trades
                - losing_trades: Number of losing trades
                - win_rate: Win rate as percentage
                - total_invested_cents: Total capital invested
        """
        cache_key = f"pnl_summary_{user_id}"

        # Try cache first
        cached_data = cache.get(cache_key)
        if cached_data is not None:
            return cached_data

        try:
            # Get all executed orders (fills)
            fills = await kalshi_service.get_fills(user_id)

            # Get active positions
            positions = await kalshi_service.get_active_positions(user_id)

            # Calculate realized P&L from fills
            realized_pnl = 0
            total_invested = 0
            trades_by_ticker: Dict[str, Dict[str, Any]] = {}

            for fill in fills:
                ticker = fill.get("ticker")
                action = fill.get("action")  # "buy" or "sell"
                count = fill.get("count", 0)
                price = fill.get("yes_price") or fill.get("no_price", 0)  # in cents
                side = fill.get("side")  # "yes" or "no"

                if ticker not in trades_by_ticker:
                    trades_by_ticker[ticker] = {
                        "buy_count": 0,
                        "buy_total_cost": 0,
                        "sell_count": 0,
                        "sell_total_revenue": 0
                    }

                if action == "buy":
                    trades_by_ticker[ticker]["buy_count"] += count
                    trades_by_ticker[ticker]["buy_total_cost"] += count * price
                    total_invested += count * price
                elif action == "sell":
                    trades_by_ticker[ticker]["sell_count"] += count
                    trades_by_ticker[ticker]["sell_total_revenue"] += count * price

            # Calculate P&L for each ticker
            total_trades = 0
            winning_trades = 0
            losing_trades = 0

            for ticker, trade_data in trades_by_ticker.items():
                # P&L = Revenue - Cost
                pnl = trade_data["sell_total_revenue"] - trade_data["buy_total_cost"]
                realized_pnl += pnl

                # Count as completed trade if sold at least 1 contract
                if trade_data["sell_count"] > 0:
                    total_trades += 1
                    if pnl > 0:
                        winning_trades += 1
                    elif pnl < 0:
                        losing_trades += 1

            # Calculate unrealized P&L from active positions
            unrealized_pnl = 0
            for position in positions:
                avg_price = position.get("average_price", 0)
                count = position.get("position", 0)
                # Note: We'd need current market price to calculate unrealized P&L
                # For now, this is a placeholder
                # unrealized_pnl += count * (current_price - avg_price)

            # Calculate win rate
            win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0.0

            summary = {
                "total_pnl_cents": realized_pnl + unrealized_pnl,
                "realized_pnl_cents": realized_pnl,
                "unrealized_pnl_cents": unrealized_pnl,
                "total_trades": total_trades,
                "winning_trades": winning_trades,
                "losing_trades": losing_trades,
                "win_rate": round(win_rate, 2),
                "total_invested_cents": total_invested
            }

            # Cache for 5 minutes
            cache.set(cache_key, summary, ttl=settings.KALSHI_PNL_CACHE_TTL)

            return summary

        except Exception as e:
            print(f"Error calculating P&L for user {user_id}: {e}")
            return {
                "total_pnl_cents": 0,
                "realized_pnl_cents": 0,
                "unrealized_pnl_cents": 0,
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0.0,
                "total_invested_cents": 0
            }

    async def calculate_daily_pnl(
        self,
        user_id: UUID,
        date: str
    ) -> Dict[str, Any]:
        """
        Calculate P&L for a specific date.

        Args:
            user_id: User's UUID
            date: Date in YYYY-MM-DD format

        Returns:
            Dictionary with daily P&L data
        """
        cache_key = f"daily_pnl_{user_id}_{date}"

        # Try cache first
        cached_data = cache.get(cache_key)
        if cached_data is not None:
            return cached_data

        try:
            # Parse date
            target_date = datetime.strptime(date, "%Y-%m-%d")
            start_ts = int(target_date.timestamp() * 1000)  # milliseconds
            end_ts = int((target_date + timedelta(days=1)).timestamp() * 1000)

            # Get fills for this date
            fills = await kalshi_service.get_fills(
                user_id,
                min_ts=start_ts,
                max_ts=end_ts
            )

            # Calculate P&L from fills
            daily_pnl = 0
            trade_count = 0
            trades_by_ticker: Dict[str, Dict[str, Any]] = {}

            for fill in fills:
                ticker = fill.get("ticker")
                action = fill.get("action")
                count = fill.get("count", 0)
                price = fill.get("yes_price") or fill.get("no_price", 0)

                if ticker not in trades_by_ticker:
                    trades_by_ticker[ticker] = {"buy_cost": 0, "sell_revenue": 0}

                if action == "buy":
                    trades_by_ticker[ticker]["buy_cost"] += count * price
                elif action == "sell":
                    trades_by_ticker[ticker]["sell_revenue"] += count * price
                    trade_count += 1

            # Calculate P&L
            for trade_data in trades_by_ticker.values():
                daily_pnl += trade_data["sell_revenue"] - trade_data["buy_cost"]

            result = {
                "date": date,
                "pnl_cents": daily_pnl,
                "trades": trade_count,
                "fills": fills
            }

            # Cache for 5 minutes
            cache.set(cache_key, result, ttl=settings.KALSHI_PNL_CACHE_TTL)

            return result

        except Exception as e:
            print(f"Error calculating daily P&L for user {user_id} on {date}: {e}")
            return {
                "date": date,
                "pnl_cents": 0,
                "trades": 0,
                "fills": []
            }


# Global P&L service instance
pnl_service = PnLService()
