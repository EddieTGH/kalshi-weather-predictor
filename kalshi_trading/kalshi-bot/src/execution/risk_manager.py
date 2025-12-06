import logging
from typing import Optional, Set, Dict

from src.api.client import KalshiClient

class RiskManager:
    """
    Enforces trading limits and prevents duplicate positions.

    Responsibilities:
    - Track active positions and exposure
    - Enforce max position count and exposure limits
    - Prevent duplicate ticker purchases
    - Manage ticker cooldown periods (prevent immediate rebuys)
    - Bootstrap state from Kalshi API on startup
    """

    def __init__(
        self,
        max_exposure_cents: Optional[int] = None,
        max_position_count: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
        verbosity: int = 1
    ):
        """
        Args:
            max_exposure_cents: Maximum total capital at risk (e.g., 500 = $5.00)
            max_position_count: Maximum number of concurrent positions
            logger: Logger instance
            verbosity: Log verbosity level (0=minimal, 1=normal, 2=verbose)
        """
        self.max_exposure_cents = max_exposure_cents
        self.max_position_count = max_position_count
        self.logger = logger or logging.getLogger(__name__)
        self.verbosity = verbosity

        # State tracking
        self.active_tickers: Set[str] = set()
        self.ticker_cooldown: Set[str] = set()
        self.total_exposure_cents: int = 0

    async def bootstrap(
        self,
        client: Optional[KalshiClient] = None,
        held_tickers: Optional[Set[str]] = None,
        active_positions: Optional[Dict] = None
    ):
        """
        Initialize RiskManager state from reconciled positions and/or API.

        This method handles three scenarios:
        1. Positions restored from history (held_tickers + active_positions provided)
        2. No history but holdings exist in API (client provided, no held_tickers)
        3. Fresh start (no positions anywhere)

        Args:
            client: KalshiClient for querying API positions
            held_tickers: Set of tickers currently held according to API
            active_positions: Dict of positions being restored from history

        The method will:
        - Add all held tickers to active_tickers (prevents duplicate trades)
        - Detect and warn about orphaned positions (held but not tracked)
        - Bootstrap from API if no held_tickers provided
        """
        if held_tickers:
            # Scenario 1: We have reconciled state from history
            tracked_tickers = set()
            if active_positions:
                tracked_tickers = set(pos_data["ticker"] for pos_data in active_positions.values())

            # Detect orphaned positions (held but not tracked by bot)
            orphaned_tickers = held_tickers - tracked_tickers

            if orphaned_tickers:
                if self.verbosity >= 1:
                    self.logger.warning(
                        f"Found {len(orphaned_tickers)} holdings not managed by bot: "
                        f"{', '.join(sorted(orphaned_tickers))}"
                    )
                    self.logger.warning(
                        "These positions will BLOCK new trades in those tickers but will NOT be sold automatically."
                    )

            # Add all held tickers to active set to prevent duplicate trades
            if self.verbosity >= 1 and tracked_tickers:
                self.logger.info(f"Bootstrapping RiskManager with {len(held_tickers)} held tickers from API...")

            for ticker in held_tickers:
                self.active_tickers.add(ticker)

        elif client:
            # Scenario 2: No reconciled state, query API directly
            await self._bootstrap_from_api(client)

        # Scenario 3: No held_tickers and no client = fresh start (nothing to do)

    async def _bootstrap_from_api(self, client: KalshiClient):
        """
        Internal method: Initialize state by querying Kalshi API.

        This is called when there are no positions to restore from history,
        but we still want to check for orphaned holdings from previous sessions.
        """
        try:
            response = await client.get_positions()
            positions = response.get("market_positions", [])

            if not positions:
                if self.verbosity >= 1:
                    self.logger.info("No existing positions found in API.")
                return

            # Track tickers we're currently holding
            bootstrapped_tickers = []
            for position in positions:
                ticker = position.get("ticker")
                if not ticker:
                    continue

                # Only track if we have a non-zero position
                position_value = position.get("position", 0)
                if position_value > 0:
                    self.active_tickers.add(ticker)

                    # Estimate exposure (position count * current price)
                    # Note: This is approximate since we don't know original buy price
                    market_exposure = position.get("market_exposure", 0)
                    if market_exposure:
                        self.total_exposure_cents += market_exposure

                    bootstrapped_tickers.append(ticker)

            if bootstrapped_tickers:
                if self.verbosity >= 2:
                    self.logger.info(
                        f"Bootstrapped from API: {len(bootstrapped_tickers)} active positions, "
                        f"${self.total_exposure_cents/100:.2f} estimated exposure"
                    )
                    self.logger.info(f"Active tickers: {', '.join(bootstrapped_tickers)}")
                elif self.verbosity >= 1:
                    self.logger.info(
                        f"Bootstrapped from API: {len(bootstrapped_tickers)} active positions"
                    )

        except Exception as e:
            self.logger.error(f"Failed to bootstrap from API: {e}", exc_info=True)

    def can_open_position(self, ticker: str, cost_cents: int) -> tuple[bool, str]:
        """
        Check if a new position can be opened given current limits.

        Args:
            ticker: Market ticker symbol
            cost_cents: Cost of position in cents (count * buy_price)

        Returns:
            (allowed, rejection_reason)
            - allowed: True if position can be opened, False otherwise
            - rejection_reason: Human-readable reason for rejection (empty if allowed)
        """
        # Check 1: Already holding this ticker
        if ticker in self.active_tickers:
            return False, f"Already holding position in {ticker}"

        # Check 2: Ticker in cooldown (recently sold)
        if ticker in self.ticker_cooldown:
            return False, f"{ticker} in cooldown (recently sold, will reset next scan)"

        # Check 3: Max position count limit
        if self.max_position_count is not None:
            if len(self.active_tickers) >= self.max_position_count:
                return False, f"Max position limit reached ({self.max_position_count})"

        # Check 4: Exposure limit
        if self.max_exposure_cents is not None:
            if self.total_exposure_cents + cost_cents > self.max_exposure_cents:
                return False, (
                    f"Would exceed exposure limit "
                    f"(current: ${self.total_exposure_cents/100:.2f}, "
                    f"new: ${cost_cents/100:.2f}, "
                    f"max: ${self.max_exposure_cents/100:.2f})"
                )

        return True, ""

    def on_position_opened(self, ticker: str, cost_cents: int):
        """
        Track a newly opened position.

        Args:
            ticker: Market ticker symbol
            cost_cents: Cost of position in cents
        """
        self.active_tickers.add(ticker)
        self.total_exposure_cents += cost_cents

        self.logger.debug(
            f"Position opened: {ticker} | "
            f"Cost: ${cost_cents/100:.2f} | "
            f"Active: {len(self.active_tickers)} | "
            f"Exposure: ${self.total_exposure_cents/100:.2f}"
        )

    def on_position_closed(self, ticker: str, cost_cents: int):
        """
        Track a closed position.

        Args:
            ticker: Market ticker symbol
            cost_cents: Original cost of position in cents
        """
        self.active_tickers.discard(ticker)
        self.ticker_cooldown.add(ticker)
        self.total_exposure_cents -= cost_cents

        self.logger.debug(
            f"Position closed: {ticker} | "
            f"Released: ${cost_cents/100:.2f} | "
            f"Active: {len(self.active_tickers)} | "
            f"Exposure: ${self.total_exposure_cents/100:.2f} | "
            f"Cooldown: {len(self.ticker_cooldown)} tickers"
        )

    def clear_cooldowns(self):
        """
        Clear ticker cooldowns.

        Should be called by strategies at the start of each scan cycle.
        This allows rebuying tickers that were sold in the previous cycle.
        """
        if self.ticker_cooldown:
            self.logger.debug(f"Cleared cooldown for {len(self.ticker_cooldown)} tickers")
        self.ticker_cooldown.clear()

    def available_capital_cents(self) -> int:
        """
        Calculate available capital for new positions.

        Returns:
            Available capital in cents (max_exposure - current_exposure)
            Returns 0 if no max_exposure set (unlimited capital)
        """
        if self.max_exposure_cents is None:
            # No exposure limit set - return large number for Kelly calculations
            return 100000  # $1000 default for Kelly when unlimited

        available = self.max_exposure_cents - self.total_exposure_cents
        return max(0, available)  # Never return negative

    def get_stats(self) -> Dict[str, any]:
        """
        Get current state statistics.

        Returns:
            Dictionary with current state info
        """
        return {
            "active_positions": len(self.active_tickers),
            "cooldown_tickers": len(self.ticker_cooldown),
            "total_exposure_cents": self.total_exposure_cents,
            "max_exposure_cents": self.max_exposure_cents,
            "max_position_count": self.max_position_count,
            "active_tickers": list(self.active_tickers)
        }
