"""
Data models for Kalshi API objects.

This module defines dataclasses that represent the core entities
in the Kalshi trading system:

- Series: A template for recurring events (e.g., "Daily NYC Weather")
- Event: A specific instance within a series (e.g., "NYC Weather Nov 21")
- Market: A tradeable binary outcome within an event (e.g., "High > 50°F?")
"""

from dataclasses import dataclass, field
from typing import Optional, List, Any
from datetime import datetime


@dataclass
class Market:
    """
    Represents a single tradeable market on Kalshi.

    A market is a binary contract where you can buy YES or NO positions.
    Prices are in cents (1-99), where the price represents the market's
    implied probability of the outcome.
    """

    # Identifiers
    ticker: str                          # Unique market identifier
    event_ticker: str                    # Parent event identifier
    market_type: str                     # Usually "binary"

    # Display info
    title: str                           # Full market question
    subtitle: Optional[str] = None       # Additional context
    yes_sub_title: Optional[str] = None  # Label for YES outcome
    no_sub_title: Optional[str] = None   # Label for NO outcome

    # Timing
    status: str = ""                     # "unopened", "open", "closed", "settled"
    created_time: Optional[str] = None
    open_time: Optional[str] = None
    close_time: Optional[str] = None
    expiration_time: Optional[str] = None

    # Pricing (in cents, 1-99)
    yes_bid: Optional[int] = None        # Best bid for YES
    yes_ask: Optional[int] = None        # Best ask for YES
    no_bid: Optional[int] = None         # Best bid for NO
    no_ask: Optional[int] = None         # Best ask for NO
    last_price: Optional[int] = None     # Last traded price

    # Volume & liquidity
    volume: int = 0                      # Total contracts traded
    volume_24h: int = 0                  # 24-hour volume
    open_interest: int = 0               # Outstanding contracts
    liquidity: Optional[int] = None      # Available liquidity

    # Settlement
    result: Optional[str] = None         # "yes", "no", or None if unsettled
    settlement_value: Optional[int] = None

    # Other fields
    category: Optional[str] = None
    can_close_early: bool = False
    risk_limit_cents: Optional[int] = None

    @classmethod
    def from_api_response(cls, data: dict) -> "Market":
        """
        Create a Market instance from API response data.

        Args:
            data: Dictionary from the Kalshi API

        Returns:
            Market instance with populated fields
        """
        return cls(
            ticker=data.get('ticker', ''),
            event_ticker=data.get('event_ticker', ''),
            market_type=data.get('market_type', 'binary'),
            title=data.get('title', ''),
            subtitle=data.get('subtitle'),
            yes_sub_title=data.get('yes_sub_title'),
            no_sub_title=data.get('no_sub_title'),
            status=data.get('status', ''),
            created_time=data.get('created_time'),
            open_time=data.get('open_time'),
            close_time=data.get('close_time'),
            expiration_time=data.get('expiration_time'),
            yes_bid=data.get('yes_bid'),
            yes_ask=data.get('yes_ask'),
            no_bid=data.get('no_bid'),
            no_ask=data.get('no_ask'),
            last_price=data.get('last_price'),
            volume=data.get('volume', 0),
            volume_24h=data.get('volume_24h', 0),
            open_interest=data.get('open_interest', 0),
            liquidity=data.get('liquidity'),
            result=data.get('result'),
            settlement_value=data.get('settlement_value'),
            category=data.get('category'),
            can_close_early=data.get('can_close_early', False),
            risk_limit_cents=data.get('risk_limit_cents'),
        )

    @property
    def mid_price(self) -> Optional[float]:
        """Calculate mid price from bid/ask spread."""
        if self.yes_bid is not None and self.yes_ask is not None:
            return (self.yes_bid + self.yes_ask) / 2
        return self.last_price

    @property
    def spread(self) -> Optional[int]:
        """Calculate bid-ask spread in cents."""
        if self.yes_bid is not None and self.yes_ask is not None:
            return self.yes_ask - self.yes_bid
        return None

    @property
    def is_active(self) -> bool:
        """Check if market is currently tradeable."""
        return self.status == "open"


@dataclass
class Series:
    """
    Represents a series of recurring events on Kalshi.

    A series is a template that defines the structure for events that
    repeat on some schedule (daily, weekly, monthly, etc.).
    """

    ticker: str                          # Series identifier (e.g., "KXHIGHNY")
    title: str                           # Human-readable name
    frequency: str                       # "daily", "weekly", etc.
    category: str                        # Category classification
    tags: List[str] = field(default_factory=list)

    # Settlement info
    settlement_sources: List[dict] = field(default_factory=list)

    # Fee structure
    fee_type: Optional[str] = None       # "quadratic", "flat", etc.
    fee_multiplier: Optional[float] = None

    @classmethod
    def from_api_response(cls, data: dict) -> "Series":
        """Create a Series instance from API response data."""
        return cls(
            ticker=data.get('ticker', ''),
            title=data.get('title', ''),
            frequency=data.get('frequency', ''),
            category=data.get('category', ''),
            tags=data.get('tags', []),
            settlement_sources=data.get('settlement_sources', []),
            fee_type=data.get('fee_type'),
            fee_multiplier=data.get('fee_multiplier'),
        )


@dataclass
class Event:
    """
    Represents a specific event within a series.

    An event groups related markets together (e.g., all temperature
    brackets for a specific day's weather forecast).
    """

    ticker: str                          # Event identifier
    series_ticker: str                   # Parent series
    title: str
    category: str = ""
    status: Optional[str] = None
    markets: List[Market] = field(default_factory=list)

    @classmethod
    def from_api_response(cls, data: dict) -> "Event":
        """Create an Event instance from API response data."""
        return cls(
            ticker=data.get('ticker', ''),
            series_ticker=data.get('series_ticker', ''),
            title=data.get('title', ''),
            category=data.get('category', ''),
            status=data.get('status'),
        )
