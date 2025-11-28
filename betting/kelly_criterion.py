"""
Kelly Criterion for Optimal Bet Sizing

Implements the Kelly Criterion for determining optimal bet sizes
based on edge and bankroll.
"""

from typing import Optional
import numpy as np


class KellyCriterion:
    """
    Kelly Criterion calculator for optimal bet sizing.

    The Kelly Criterion determines the optimal fraction of bankroll
    to bet based on the expected edge and odds.
    """

    @staticmethod
    def calculate_kelly_fraction(win_prob: float,
                                   odds: float,
                                   fractional: bool = True) -> float:
        """
        Calculate Kelly fraction for binary bet.

        Args:
            win_prob: Probability of winning (0 to 1)
            odds: Decimal odds (e.g., 2.0 for even money)
            fractional: If True, use fractional Kelly (typically 0.5x or 0.25x)
                       for risk management

        Returns:
            Fraction of bankroll to bet (0 to 1)
        """
        # Kelly formula: f = (bp - q) / b
        # where:
        #   f = fraction of bankroll to bet
        #   b = odds - 1 (net odds)
        #   p = win probability
        #   q = lose probability (1 - p)

        b = odds - 1.0
        p = win_prob
        q = 1.0 - p

        # Calculate full Kelly
        kelly_fraction = (b * p - q) / b

        # Ensure non-negative
        kelly_fraction = max(0.0, kelly_fraction)

        # Cap at 100% of bankroll
        kelly_fraction = min(1.0, kelly_fraction)

        # Apply fractional Kelly for risk management
        if fractional:
            kelly_fraction *= 0.25  # Quarter Kelly is conservative

        return kelly_fraction

    @staticmethod
    def calculate_bet_size(bankroll: float,
                           win_prob: float,
                           market_price: float,
                           max_bet: Optional[float] = None,
                           fractional: bool = True) -> float:
        """
        Calculate dollar amount to bet.

        Args:
            bankroll: Current bankroll in dollars
            win_prob: Predicted probability of winning
            market_price: Current market price (0 to 1)
            max_bet: Optional maximum bet size
            fractional: If True, use fractional Kelly

        Returns:
            Dollar amount to bet
        """
        # Convert market price to decimal odds
        # For a binary market trading at price p, odds for "Yes" are 1/p
        if market_price <= 0 or market_price >= 1:
            return 0.0

        odds = 1.0 / market_price

        # Calculate Kelly fraction
        kelly_frac = KellyCriterion.calculate_kelly_fraction(
            win_prob, odds, fractional
        )

        # Calculate bet size
        bet_size = bankroll * kelly_frac

        # Apply maximum bet limit
        if max_bet is not None:
            bet_size = min(bet_size, max_bet)

        return bet_size

    @staticmethod
    def calculate_edge(win_prob: float, market_price: float) -> float:
        """
        Calculate expected edge.

        Args:
            win_prob: Predicted probability of winning
            market_price: Current market price

        Returns:
            Expected edge as a fraction (positive means +EV)
        """
        # Edge = (win_prob * payout) - cost
        # For Yes bet at market_price:
        #   Cost = market_price
        #   Payout if win = 1.0
        #   Expected value = win_prob * 1.0 - market_price

        edge = win_prob - market_price
        return edge

    @staticmethod
    def should_bet(win_prob: float,
                   market_price: float,
                   min_edge: float = 0.02) -> bool:
        """
        Determine if a bet should be placed.

        Args:
            win_prob: Predicted probability of winning
            market_price: Current market price
            min_edge: Minimum edge required to bet (default 2%)

        Returns:
            True if bet should be placed
        """
        edge = KellyCriterion.calculate_edge(win_prob, market_price)
        return edge >= min_edge


class RiskManager:
    """
    Risk management rules for betting.
    """

    def __init__(self,
                 max_bet_fraction: float = 0.1,
                 max_single_bet: Optional[float] = None,
                 max_daily_risk: Optional[float] = None):
        """
        Initialize risk manager.

        Args:
            max_bet_fraction: Maximum fraction of bankroll per bet
            max_single_bet: Maximum dollar amount for single bet
            max_daily_risk: Maximum dollar amount at risk per day
        """
        self.max_bet_fraction = max_bet_fraction
        self.max_single_bet = max_single_bet
        self.max_daily_risk = max_daily_risk
        self.daily_risk_used = 0.0

    def apply_limits(self, bet_size: float, bankroll: float) -> float:
        """
        Apply risk management limits to bet size.

        Args:
            bet_size: Proposed bet size
            bankroll: Current bankroll

        Returns:
            Adjusted bet size after applying limits
        """
        # Limit by bankroll fraction
        max_by_fraction = bankroll * self.max_bet_fraction
        bet_size = min(bet_size, max_by_fraction)

        # Limit by absolute maximum
        if self.max_single_bet is not None:
            bet_size = min(bet_size, self.max_single_bet)

        # Limit by daily risk
        if self.max_daily_risk is not None:
            remaining_daily = self.max_daily_risk - self.daily_risk_used
            bet_size = min(bet_size, max(0.0, remaining_daily))

        return bet_size

    def record_bet(self, bet_size: float):
        """Record a bet for daily risk tracking."""
        self.daily_risk_used += bet_size

    def reset_daily(self):
        """Reset daily risk counter."""
        self.daily_risk_used = 0.0
