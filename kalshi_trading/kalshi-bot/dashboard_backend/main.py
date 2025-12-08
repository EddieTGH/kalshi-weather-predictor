"""
FastAPI backend for weather trading bot dashboard.
"""
from fastapi import FastAPI, Depends, HTTPException, status, Query
from fastapi.responses import JSONResponse
from datetime import datetime
from typing import Optional, List
import uvicorn

from config import settings
from models import (
    LoginRequest,
    LoginResponse,
    ErrorResponse,
    Prediction,
    Signal,
    Observation,
    SuccessResponse,
    BotExecutionRequest,
    BotExecutionResponse
)
from database import db
from auth import verify_password, create_access_token
from middleware import add_cors_middleware, get_current_user_from_token
from services.file_service import file_service
from services.nws_service import nws_service
from services.kalshi_service import kalshi_service
from services.pnl_service import pnl_service
from services.log_service import log_service
from services.bot_execution_service import bot_execution_service


# Initialize FastAPI app
app = FastAPI(
    title="Weather Trading Bot Dashboard API",
    description="API for monitoring weather trading bot predictions, positions, and P&L",
    version="1.0.0"
)

# Add CORS middleware
add_cors_middleware(app)


# ============================================================================
# Startup / Shutdown Events
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize database on startup."""
    print("🚀 Starting dashboard backend...")
    print(f"📁 Frontend data directory: {settings.FRONTEND_DATA_DIR}")
    print(f"🔐 JWT expiration: {settings.JWT_EXPIRATION_HOURS} hours")
    print(f"🌐 CORS origins: {settings.CORS_ORIGINS}")
    print(f"🔧 API Mode: {settings.API_MODE}")

    if settings.is_local_mode:
        print("✅ Running in LOCAL mode (no database, users from env vars)")
        # Check if users are configured
        if settings.USER_1_USERNAME:
            print(f"   👤 User 1: {settings.USER_1_USERNAME}")
        if settings.USER_2_USERNAME:
            print(f"   👤 User 2: {settings.USER_2_USERNAME}")
    else:
        # Initialize database schema (production mode)
        try:
            db.initialize_schema()
            print("✅ Database schema initialized (production mode)")
        except Exception as e:
            print(f"⚠️  Database initialization failed: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    print("👋 Shutting down dashboard backend...")


# ============================================================================
# Root Endpoint
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Weather Trading Bot Dashboard API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "auth": {
                "login": "POST /auth/login",
                "verify": "GET /auth/verify"
            },
            "predictions": {
                "latest": "GET /api/predictions/latest",
                "history": "GET /api/predictions/history"
            },
            "signals": {
                "latest": "GET /api/signals/latest",
                "by_date": "GET /api/signals"
            },
            "observations": {
                "latest": "GET /api/observations/latest",
                "history": "GET /api/observations/history"
            }
        }
    }


# ============================================================================
# Authentication Endpoints
# ============================================================================

@app.post(
    "/auth/login",
    response_model=LoginResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Invalid credentials"},
        500: {"model": ErrorResponse, "description": "Server error"}
    }
)
async def login(login_data: LoginRequest):
    """
    Authenticate user and return JWT token.

    The frontend should hash the password with bcrypt before sending.
    """
    # Get user from database
    user = db.get_user_by_username(login_data.username)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password"
        )

    # Verify password hash
    if not verify_password(login_data.password_hash, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password"
        )

    # Create JWT token
    access_token = create_access_token(user.id, user.username)

    return LoginResponse(
        access_token=access_token,
        token_type="bearer",
        username=user.username
    )


@app.post("/auth/logout")
async def logout():
    """
    Logout user (client should delete token).

    JWT tokens are stateless, so logout is handled client-side.
    """
    return SuccessResponse(message="Logged out successfully")


@app.get("/auth/verify")
async def verify_token(current_user = Depends(get_current_user_from_token)):
    """
    Verify JWT token validity.

    Returns user information if token is valid.
    """
    return {
        "valid": True,
        "username": current_user.username,
        "user_id": str(current_user.id)
    }


# ============================================================================
# Predictions Endpoints
# ============================================================================

@app.get(
    "/api/predictions/latest",
    response_model=Optional[Prediction],
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_latest_prediction():
    """
    Get the most recent weather prediction.

    Requires authentication.
    """
    prediction = file_service.get_latest_prediction()

    if not prediction:
        return JSONResponse(
            status_code=404,
            content={"detail": "No predictions found"}
        )

    return prediction


@app.get(
    "/api/predictions/history",
    response_model=List[Prediction],
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_prediction_history(
    days: int = Query(7, ge=1, le=365, description="Number of days of history to return")
):
    """
    Get prediction history.

    Requires authentication.
    """
    # Get predictions (already sorted by timestamp desc)
    predictions = file_service.get_predictions()

    # Filter by days (approximate based on count)
    # Assuming 1-3 predictions per day, limit to days * 3
    limit = days * 3
    predictions = predictions[:limit]

    return predictions


# ============================================================================
# Signals Endpoints
# ============================================================================

@app.get(
    "/api/signals/latest",
    response_model=List[Signal],
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_latest_signals():
    """
    Get the most recent set of trading signals.

    Returns signals from the latest prediction run.

    Requires authentication.
    """
    signals = file_service.get_latest_signals()
    return signals


@app.get(
    "/api/signals",
    response_model=List[Signal],
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_signals(
    target_date: Optional[str] = Query(None, description="Filter by target date (YYYY-MM-DD)"),
    limit: int = Query(50, ge=1, le=500, description="Maximum number of signals to return")
):
    """
    Get trading signals, optionally filtered by target date.

    Requires authentication.
    """
    signals = file_service.get_signals(target_date=target_date, limit=limit)
    return signals


# ============================================================================
# Observations Endpoints
# ============================================================================

@app.get(
    "/api/observations/latest",
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_latest_observation():
    """
    Get the most recent weather observation from NWS API (live).

    Falls back to file data if NWS API fails.

    Requires authentication.
    """
    # Try to get live NWS data first
    observation = nws_service.get_current_observation()

    # Fallback to file data if NWS fails
    if not observation:
        print("⚠️  NWS API failed, falling back to file data")
        file_observation = file_service.get_latest_observation()
        if file_observation:
            return file_observation
        else:
            return JSONResponse(
                status_code=404,
                content={"detail": "No observations found"}
            )

    return observation


@app.get(
    "/api/observations/history",
    response_model=List[Observation],
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_observation_history(
    limit: int = Query(50, ge=1, le=1000, description="Maximum number of observations to return"),
    date: Optional[str] = Query(None, description="Filter by date (YYYY-MM-DD)")
):
    """
    Get observation history from file.

    Requires authentication.
    """
    observations = file_service.get_observations(limit=limit, date=date)
    return observations


# ============================================================================
# Positions Endpoints
# ============================================================================

@app.get(
    "/api/positions/active",
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_active_positions(current_user = Depends(get_current_user_from_token)):
    """
    Get active trading positions from Kalshi API.

    Requires authentication. Returns positions for the authenticated user only.
    """
    positions = await kalshi_service.get_active_positions(current_user.id)
    return {"positions": positions}


@app.get(
    "/api/positions/resting",
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_resting_orders(current_user = Depends(get_current_user_from_token)):
    """
    Get resting (unfilled) orders from Kalshi API.

    Requires authentication. Returns orders for the authenticated user only.
    """
    orders = await kalshi_service.get_resting_orders(current_user.id)
    return {"orders": orders}


# ============================================================================
# P&L Endpoints
# ============================================================================

@app.get(
    "/api/pnl/summary",
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_pnl_summary(current_user = Depends(get_current_user_from_token)):
    """
    Get P&L summary for the authenticated user.

    Includes:
    - Total P&L (realized + unrealized)
    - Number of trades
    - Win rate
    - Total invested capital

    Requires authentication.
    """
    summary = await pnl_service.calculate_pnl_summary(current_user.id)
    return summary


@app.get(
    "/api/pnl/daily",
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_daily_pnl(
    date: str = Query(..., description="Date in YYYY-MM-DD format"),
    current_user = Depends(get_current_user_from_token)
):
    """
    Get P&L for a specific date.

    Requires authentication.
    """
    daily_pnl = await pnl_service.calculate_daily_pnl(current_user.id, date)
    return daily_pnl


@app.get(
    "/api/balance",
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_balance(current_user = Depends(get_current_user_from_token)):
    """
    Get account balance from Kalshi API.

    Requires authentication.
    """
    balance = await kalshi_service.get_balance(current_user.id)
    if not balance:
        return JSONResponse(
            status_code=404,
            content={"detail": "Balance not found"}
        )
    return balance


# ============================================================================
# Logs Endpoints
# ============================================================================

@app.get(
    "/api/logs",
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_logs(
    lines: int = Query(100, ge=1, le=1000, description="Number of log lines to return"),
    keyword: Optional[str] = Query(None, description="Search keyword (case-insensitive)"),
    date: Optional[str] = Query(None, description="Filter by date (YYYY-MM-DD)")
):
    """
    Get bot log lines.

    Supports filtering by keyword and date.

    Requires authentication.
    """
    if keyword or date:
        # Search with filters
        logs = log_service.search_logs(keyword=keyword, lines=lines, date_filter=date)
    else:
        # Get latest logs
        logs = log_service.get_latest_logs(lines=lines)

    return {
        "lines": len(logs),
        "logs": logs
    }


@app.get(
    "/api/logs/info",
    dependencies=[Depends(get_current_user_from_token)]
)
async def get_log_file_info():
    """
    Get log file information (size, last modified, etc.).

    Requires authentication.
    """
    info = log_service.get_log_file_info()
    return info


# ============================================================================
# Bot Execution Endpoint
# ============================================================================

@app.post(
    "/api/bot/execute",
    response_model=BotExecutionResponse,
    dependencies=[Depends(get_current_user_from_token)]
)
async def execute_bot(
    request: BotExecutionRequest,
    current_user = Depends(get_current_user_from_token)
):
    """
    Execute the trading bot on-demand with custom parameters.

    This endpoint:
    1. Runs the prediction model to forecast today's high temperature
    2. Fetches available weather markets from Kalshi
    3. Evaluates markets based on expected value and Kelly criterion
    4. Places bets on markets that meet the criteria
    5. Returns detailed execution results

    Requires authentication. Only executes for the authenticated user's account.
    """
    # Get Kalshi client for this user
    # Note: kalshi_service will create a client based on user credentials
    client = await kalshi_service.get_client(current_user.id)

    # Execute bot
    result = await bot_execution_service.execute_bot(
        request=request,
        kalshi_client=client,
        user_id=str(current_user.id)
    )

    return result


# ============================================================================
# Health Check Endpoint
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "weather-trading-dashboard-backend"
    }


# ============================================================================
# Run Server (for development)
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        app,  # Pass the app object directly to avoid sys.path conflicts
        host="0.0.0.0",
        port=8000,
        reload=False,  # Disabled reload to avoid import string requirement
        log_level="info"
    )
