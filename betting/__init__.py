"""
Betting Strategy Module for Kalshi Temperature Markets

This module provides tools for converting temperature predictions into
profitable betting decisions, including market simulation, bet sizing,
and backtesting.
"""

from .market_simulator import MarketSimulator
from .betting_strategy import BettingStrategy
from .kelly_criterion import KellyCriterion
from .backtest import Backtester

__all__ = [
    'MarketSimulator',
    'BettingStrategy',
    'KellyCriterion',
    'Backtester',
]
