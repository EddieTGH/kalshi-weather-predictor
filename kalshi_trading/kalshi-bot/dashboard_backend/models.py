"""
Pydantic models for request/response validation and database schemas.
"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from uuid import UUID


# ============================================================================
# Authentication Models
# ============================================================================

class LoginRequest(BaseModel):
    """Request body for user login."""
    username: str = Field(..., min_length=3, max_length=50)
    password_hash: str = Field(..., description="Bcrypt hash of the password (hashed on frontend)")


class LoginResponse(BaseModel):
    """Response body for successful login."""
    access_token: str
    token_type: str = "bearer"
    username: str


class TokenData(BaseModel):
    """Data extracted from JWT token."""
    user_id: UUID
    username: str


# ============================================================================
# User Models
# ============================================================================

class User(BaseModel):
    """User model for database."""
    id: UUID
    username: str
    password_hash: str
    kalshi_api_key: str
    kalshi_private_key_path: Optional[str] = None
    created_at: datetime


class UserCreate(BaseModel):
    """Model for creating a new user."""
    username: str = Field(..., min_length=3, max_length=50)
    password_hash: str
    kalshi_api_key: str
    kalshi_private_key_path: Optional[str] = None


# ============================================================================
# Dashboard Data Models
# ============================================================================

class Prediction(BaseModel):
    """Weather prediction model."""
    timestamp: float
    iso_time: str
    target_date: str
    mu: float = Field(..., description="Mean temperature forecast (°F)")
    sigma: float = Field(..., description="Standard deviation of forecast (°F)")
    models: Dict[str, Any] = Field(default_factory=dict)


class Signal(BaseModel):
    """Trading signal model."""
    timestamp: float
    iso_time: str
    ticker: str
    side: str  # "yes", "no", or "n/a"
    threshold: float
    model_prob: float
    market_prob: float
    edge: float
    kelly_fraction: float
    bet_size_cents: int
    count: int
    decision: str  # "BUY", "NO_EV", "NO_MARGIN", "KELLY_ZERO", etc.


class Observation(BaseModel):
    """NWS weather observation model."""
    timestamp: float
    iso_time: str
    temperature_f: float
    station: str


class Position(BaseModel):
    """Active trading position model."""
    ticker: str
    side: str  # "yes" or "no"
    threshold: Optional[float] = None
    entry_price: int  # in cents
    entry_time: float
    count: int
    current_price: Optional[int] = None  # in cents
    unrealized_pnl_cents: Optional[int] = None


class ActivePositionsResponse(BaseModel):
    """Response containing active positions."""
    timestamp: float
    iso_time: str
    positions: List[Position]


class Order(BaseModel):
    """Resting order model."""
    order_id: str
    ticker: str
    action: str  # "buy" or "sell"
    side: str  # "yes" or "no"
    count: int
    remaining_count: int
    price: int  # in cents
    status: str  # "resting", "executed", "canceled"
    created_ts: float


class RestingOrdersResponse(BaseModel):
    """Response containing resting orders."""
    orders: List[Order]


class PnLSummary(BaseModel):
    """P&L summary model."""
    total_pnl_cents: int
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float  # percentage
    total_invested_cents: int
    total_returned_cents: int


class DailyPnL(BaseModel):
    """Daily P&L model."""
    date: str
    pnl_cents: int
    trades: int
    fills: List[Dict[str, Any]]


# ============================================================================
# API Response Models
# ============================================================================

class ErrorResponse(BaseModel):
    """Standard error response."""
    detail: str
    timestamp: Optional[str] = None


class SuccessResponse(BaseModel):
    """Standard success response."""
    message: str
    data: Optional[Any] = None


# ============================================================================
# Bot Execution Models
# ============================================================================

class BotExecutionRequest(BaseModel):
    """Request body for running the trading bot on-demand."""
    # Execution mode
    simulation_mode: bool = Field(default=True, description="If True, simulate orders without placing them")

    # Bot parameters
    max_exposure_cents: int = Field(default=3000, ge=100, le=100000, description="Max total capital at risk in cents")
    max_position_count: int = Field(default=10, ge=1, le=50, description="Max number of concurrent positions")
    verbosity: int = Field(default=1, ge=0, le=2, description="Log verbosity level")

    # Strategy parameters
    location: str = Field(default="DEN", description="Location code (e.g., DEN for Denver)")
    prediction_hour: int = Field(default=11, ge=0, le=23, description="Hour to run prediction")
    prediction_window_end: int = Field(default=16, ge=0, le=23, description="Latest hour to allow predictions")
    min_ev: float = Field(default=0.01, ge=0, le=1, description="Minimum EV to place trade")
    rel_margin: float = Field(default=0.02, ge=0, le=1, description="Model prob must exceed market by this")
    kelly_frac: float = Field(default=0.5, ge=0.1, le=1, description="Fraction of full Kelly")
    f_cap: float = Field(default=0.02, ge=0.01, le=1.0, description="Max fraction of bankroll per trade")
    enable_market_normalization: bool = Field(default=False, description="Normalize market probs")
    max_bet_per_market_cents: int = Field(default=200, ge=10, le=10000, description="Hard cap per market")
    take_profit_cents: int = Field(default=15, ge=1, le=100, description="Auto take-profit at +X cents")


class BotExecutionBet(BaseModel):
    """Details of a single bet placed by the bot."""
    ticker: str
    side: str  # "yes" or "no"
    market_integers: List[int]
    model_prob: float
    market_prob: float
    ev: float
    kelly_fraction: float
    count: int
    price_cents: int
    total_cost_cents: int
    success: bool
    error: Optional[str] = None


class BotExecutionResponse(BaseModel):
    """Response from bot execution."""
    success: bool
    message: str
    simulation_mode: bool = Field(..., description="Whether this was a simulation or real execution")

    # Prediction details
    target_date: str
    mu: float = Field(..., description="Predicted mean temperature (°F)")
    sigma: float = Field(..., description="Standard deviation (°F)")
    range_95_low: float = Field(..., description="95% confidence interval lower bound")
    range_95_high: float = Field(..., description="95% confidence interval upper bound")

    # Market evaluation
    markets_found: int
    markets_evaluated: int

    # Betting results
    bets_attempted: int
    bets_successful: int
    bets_failed: int
    total_capital_deployed_cents: int

    # Bet details
    bets: List[BotExecutionBet]

    # Execution logs
    logs: List[str] = Field(default_factory=list, description="Execution logs from bot")

    # Additional info
    execution_time_seconds: float
    timestamp: str
    error: Optional[str] = None
