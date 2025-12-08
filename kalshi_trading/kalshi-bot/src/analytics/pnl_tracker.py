import logging
from typing import Dict, Optional

class PnLTracker:
    """
    Tracks and calculates profit/loss in real-time as positions close.

    Responsibilities:
    - Calculate P&L per position when it closes
    - Track aggregate metrics (total P&L, win rate, position count)
    - Log P&L information for visibility
    """

    def __init__(self, logger: Optional[logging.Logger] = None, verbosity: int = 1):
        """
        Args:
            logger: Logger instance for outputting P&L information
            verbosity: Log verbosity level (0=minimal, 1=normal, 2=verbose)
        """
        self.logger = logger or logging.getLogger(__name__)
        self.verbosity = verbosity

        # Aggregate statistics
        self.total_pnl_cents: int = 0
        self.closed_positions: int = 0
        self.winning_positions: int = 0
        self.total_revenue_cents: int = 0
        self.total_cost_cents: int = 0

    def calculate_position_pnl(self, position_data: dict) -> int:
        """
        Calculate P&L for a closed position.

        Args:
            position_data: Dictionary with keys:
                - bought_qty: Number of contracts bought
                - sold_qty: Number of contracts sold
                - buy_price: Price per contract bought (in cents)
                - sell_price: Price per contract sold (in cents)

        Returns:
            P&L in cents (revenue - cost)
        """
        bought_qty = position_data.get('bought_qty', 0)
        sold_qty = position_data.get('sold_qty', 0)
        buy_price = position_data.get('buy_price', 0)
        sell_price = position_data.get('sell_price', 0)

        # Revenue from selling
        revenue = sold_qty * sell_price

        # Cost from buying
        cost = bought_qty * buy_price

        # P&L = Revenue - Cost
        pnl = revenue - cost

        return pnl

    def on_position_closed(self, position_data: dict):
        """
        Called when a position closes. Calculates and logs P&L.

        Args:
            position_data: Dictionary with keys:
                - ticker: Market ticker
                - bought_qty: Number of contracts bought
                - sold_qty: Number of contracts sold
                - buy_price: Price per contract bought (in cents)
                - sell_price: Price per contract sold (in cents)
        """
        ticker = position_data.get('ticker', 'UNKNOWN')
        bought_qty = position_data.get('bought_qty', 0)
        sold_qty = position_data.get('sold_qty', 0)
        buy_price = position_data.get('buy_price', 0)
        sell_price = position_data.get('sell_price', 0)

        # Calculate P&L
        pnl_cents = self.calculate_position_pnl(position_data)

        # Update aggregates
        self.total_pnl_cents += pnl_cents
        self.closed_positions += 1
        self.total_revenue_cents += sold_qty * sell_price
        self.total_cost_cents += bought_qty * buy_price

        if pnl_cents > 0:
            self.winning_positions += 1

        # Calculate win rate
        win_rate = (self.winning_positions / self.closed_positions * 100) if self.closed_positions > 0 else 0

        # Format position details
        position_summary = (
            f"bought={bought_qty}@{buy_price}¢, "
            f"sold={sold_qty}@{sell_price}¢"
        )

        # Log individual position P&L with aggregate stats (always show - minimal level)
        if self.verbosity >= 0:
            self.logger.info(
                f"Position closed: {ticker} | "
                f"{position_summary} | "
                f"P&L: ${pnl_cents/100:+.2f} | "
                f"Total P&L: ${self.total_pnl_cents/100:.2f} | "
                f"Win rate: {win_rate:.0f}% ({self.winning_positions}/{self.closed_positions})"
            )

    def get_stats(self) -> Dict[str, any]:
        """
        Get current P&L statistics.

        Returns:
            Dictionary with current stats:
                - total_pnl_cents: Total P&L in cents
                - total_pnl_dollars: Total P&L in dollars
                - closed_positions: Number of closed positions
                - winning_positions: Number of winning positions
                - losing_positions: Number of losing positions
                - win_rate: Win rate percentage (0-100)
                - total_revenue_cents: Total revenue in cents
                - total_cost_cents: Total cost in cents
        """
        losing_positions = self.closed_positions - self.winning_positions
        win_rate = (self.winning_positions / self.closed_positions * 100) if self.closed_positions > 0 else 0

        return {
            "total_pnl_cents": self.total_pnl_cents,
            "total_pnl_dollars": self.total_pnl_cents / 100,
            "closed_positions": self.closed_positions,
            "winning_positions": self.winning_positions,
            "losing_positions": losing_positions,
            "win_rate": win_rate,
            "total_revenue_cents": self.total_revenue_cents,
            "total_cost_cents": self.total_cost_cents
        }

    def print_summary(self):
        """
        Print a formatted P&L summary to the logger.
        """
        stats = self.get_stats()

        self.logger.info("=" * 60)
        self.logger.info("P&L SUMMARY")
        self.logger.info("=" * 60)
        self.logger.info(f"Total P&L:         ${stats['total_pnl_dollars']:+.2f}")
        self.logger.info(f"Positions Closed:  {stats['closed_positions']}")
        self.logger.info(f"Winning:           {stats['winning_positions']} ({stats['win_rate']:.1f}%)")
        self.logger.info(f"Losing:            {stats['losing_positions']}")
        self.logger.info(f"Total Revenue:     ${stats['total_revenue_cents']/100:.2f}")
        self.logger.info(f"Total Cost:        ${stats['total_cost_cents']/100:.2f}")
        self.logger.info("=" * 60)
