import asyncio
import logging
import time
from datetime import datetime
from typing import Set

from src.strategies.base import Strategy

class PennyPicker(Strategy):
    """
    Simple strategy: Buy at X cents, sell at Y cents on matching markets.
    """

    def __init__(
        self,
        target_prefix: str,
        buy: int,
        sell: int,
        purchase: tuple[float, str],  # (amount, unit) e.g., (10, 'contracts') or (0.10, 'dollars')
        min_hours: int = 1,
        max_hours: int = 24,
        scan_interval: int = 60
    ):
        """
        Args:
            target_prefix: Market ticker prefix to scan (e.g., "KXNCAAMBGAME")
            buy: Buy price in cents (e.g., 1 = 1 cent)
            sell: Sell price in cents (e.g., 2 = 2 cents)
            purchase: Tuple of (amount, unit) where:
                - unit is 'contracts' or 'dollars'
                - amount is the number of contracts or dollar amount
                - Examples: (10, 'contracts'), (0.10, 'dollars')
            min_hours: Minimum hours until event (can be negative for live events)
            max_hours: Maximum hours until event
            scan_interval: Seconds between scan cycles
        """
        super().__init__()
        self.target_prefix = target_prefix
        self.buy_price = buy
        self.sell_price = sell
        self.min_hours = min_hours
        self.max_hours = max_hours
        self.scan_interval = scan_interval

        # Parse purchase config
        amount, unit = purchase
        if unit == 'contracts':
            self.purchase_mode = 'contracts'
            self.target_contracts = int(amount)
        elif unit == 'dollars':
            self.purchase_mode = 'dollars'
            self.target_dollars = float(amount)
        else:
            raise ValueError(f"Invalid purchase unit: {unit}. Must be 'contracts' or 'dollars'")

        self.seen_tickers: Set[str] = set()
        self.logger = logging.getLogger(f"PennyPicker[{target_prefix}]")

    async def run(self):
        """
        Main scanning loop.
        """
        self.running = True

        # Format purchase info for logging
        if self.purchase_mode == 'contracts':
            purchase_str = f"{self.target_contracts} contracts"
        else:
            purchase_str = f"${self.target_dollars:.2f}"

        if self.ctx.verbosity >= 1:
            self.logger.info(
                f"Started. target={self.target_prefix}, "
                f"buy={self.buy_price}¢, sell={self.sell_price}¢, "
                f"purchase={purchase_str}"
            )

        while self.running:
            try:
                await self._scan_cycle()
            except Exception as e:
                # Always show scan failures (critical for debugging)
                self.logger.error(f"Scan cycle failed: {e}", exc_info=True)
                # Log that we're continuing despite the failure
                if self.ctx.verbosity >= 1:
                    self.logger.info(f"Continuing... next scan in {self.scan_interval}s")

            await asyncio.sleep(self.scan_interval)

    async def _scan_cycle(self):
        """
        Fetch markets and filter them.
        """
        # Clear cooldowns at start of each scan cycle
        self.ctx.trader.risk_manager.clear_cooldowns()

        # Track filter statistics
        stats = {
            "total": 0,
            "seen": 0,
            "inactive": 0,
            "expensive": 0,
            "wrong_timing": 0,
            "matched": 0
        }

        current_time = time.time()
        cursor = None
        pages_checked = 0

        while True:
            response = await self.ctx.client.get_markets(
                series_ticker=self.target_prefix,
                limit=1000,
                cursor=cursor
            )
            markets = response.get("markets", [])
            pages_checked += 1

            for market in markets:
                stats["total"] += 1
                ticker = market.get("ticker")

                # Filter 1: Already seen
                if ticker in self.seen_tickers:
                    stats["seen"] += 1
                    continue

                # Filter 2: Market must be active (not initialized, settled, etc.)
                if market.get("status") != "active":
                    stats["inactive"] += 1
                    continue

                # Filter 3: Price filter - must be at or below buy price
                yes_ask = market.get("yes_ask")
                if yes_ask is None or yes_ask > self.buy_price:
                    stats["expensive"] += 1
                    continue

                # Filter 4: Time window (when the event actually happens, not when market closes)
                event_time_str = market.get("expected_expiration_time")
                if not event_time_str:
                    stats["wrong_timing"] += 1
                    continue

                # Parse ISO 8601 timestamp
                event_ts = datetime.fromisoformat(event_time_str.replace('Z', '+00:00')).timestamp()
                hours_until_event = (event_ts - current_time) / 3600

                if self.min_hours <= hours_until_event <= self.max_hours:
                    await self._emit_signal(market)
                    stats["matched"] += 1
                else:
                    stats["wrong_timing"] += 1

            # Stop if we found matches or ran out of pages
            if stats["matched"] > 0:
                if self.ctx.verbosity >= 1:
                    self.logger.info(
                        f"Scan complete: checked {stats['total']} markets "
                        f"({stats['seen']} seen, {stats['inactive']} inactive, "
                        f"{stats['expensive']} expensive, {stats['wrong_timing']} timing). "
                        f"Found {stats['matched']} matches."
                    )
                break

            cursor = response.get("cursor")
            if not cursor:
                # Only log scans with 0 matches at verbose level to reduce noise
                if self.ctx.verbosity >= 2:
                    self.logger.info(
                        f"Scan complete: checked {stats['total']} markets "
                        f"({stats['seen']} seen, {stats['inactive']} inactive, "
                        f"{stats['expensive']} expensive, {stats['wrong_timing']} timing). "
                        f"Found 0 matches."
                    )
                break

    async def _emit_signal(self, market: dict):
        """
        Emit a trade signal for this market.
        """
        ticker = market.get("ticker")
        self.seen_tickers.add(ticker)

        # Calculate contract count based on purchase mode
        if self.purchase_mode == 'contracts':
            count = self.target_contracts
        else:  # dollars
            # Convert dollars to contracts: (dollars * 100 cents/dollar) / price_per_contract
            count = int((self.target_dollars * 100) / self.buy_price)
            count = max(1, count)  # At least 1 contract

        if self.ctx.verbosity >= 1:
            self.logger.info(f"Signal: {ticker} (buying {count} contracts)")

        await self.signal(
            ticker,
            side="yes",
            buy=self.buy_price,
            sell=self.sell_price,
            count=count
        )
