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
