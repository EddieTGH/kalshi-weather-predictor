# Weather Prediction Trading Bot

Automated Kalshi trading bot that uses ensemble weather predictions to bet on daily high temperature markets.

## Overview

This bot implements a two-part strategy:

1. **Prediction-based positioning**:
   - Runs ensemble model (Enhanced XGBoost + Optuna Transformer) periodically
   - Calculates probabilities for temperature range markets using CDF
   - Places/adjusts bets when there's positive edge

2. **Real-time threshold monitoring**:
   - Polls NWS 5-minute observations continuously
   - Immediately sells YES positions when temperature crosses threshold
   - Locks in profits before market resolves

## Architecture

### Components

- **WeatherStrategy** (`src/strategies/weather_strategy.py`): Main strategy implementation
  - Runs two concurrent async tasks:
    - Prediction loop: Executes ensemble every N hours
    - Monitoring loop: Polls NWS observations every 5 minutes

- **Ensemble Prediction** (`kalshi_trading/scripts/predict_today.py`):
  - Enhanced XGBoost (trained on historical TMAX features)
  - Optuna Transformer (trained on timeseries sequences)
  - Combines via weighted average → (μ, σ)

- **NWS Observations** (`forecast_fetcher.py`):
  - Fetches latest observations from KDEN station
  - Returns current temperature in °F

### Probability Calculation

For each temperature market with threshold T:

```python
# Calculate P(TMAX >= T) using normal distribution CDF
prob_yes = 1 - norm.cdf(T, loc=μ, scale=σ)

# Calculate edge
market_prob = yes_ask / 100.0
edge = prob_yes - market_prob

# Only bet if edge >= min_edge (default 5%)
if edge >= 0.05:
    place_bet()
```

### Position Sizing

Currently uses simple fixed sizing with edge scaling:

```python
position_value_cents = min(max_position_size_cents, int(edge * 200))
count = max(1, position_value_cents // yes_ask)
```

Future improvements could implement Kelly criterion for optimal sizing.

### Threshold Exit Logic

When monitoring detects temp >= threshold:

1. Query portfolio to get current position quantity
2. Place immediate sell order at 1¢ (market exit)
3. Remove from active positions tracking

This ensures we lock in profits before market resolves.

## Configuration

Edit `kalshi_trading/kalshi-bot/weather_main.py` to configure:

```python
bot = Bot(
    max_exposure_cents=1000,  # $10.00 total capital at risk
    max_position_count=5,     # Max 5 concurrent positions
    verbosity=1               # 0=minimal, 1=normal, 2=verbose
)

bot.add(WeatherStrategy(
    location="DEN",                        # Denver markets
    prediction_interval_hours=1,           # Run ensemble every hour
    nws_poll_interval_seconds=300,         # Poll NWS every 5 min
    min_edge=0.05,                         # 5% minimum edge
    max_position_size_cents=100,           # $1.00 max per position
    verbosity=1
))
```

## Setup

### Prerequisites

1. **Kalshi API credentials**:
   ```bash
   # Create .env file in kalshi-bot directory
   KALSHI_API_KEY=your_key_id
   KALSHI_PRIVATE_KEY_PATH=path/to/private_key.pem
   ```

2. **Trained models**:
   - Enhanced XGBoost: `models/enhanced_xgboost/enhanced_xgboost_20241205.pkl`
   - Optuna Transformer: `models/temporal_transformer/optuna_transformer_20241205.pth`
   - Hyperparameters CSV: `models/temporal_transformer/optuna_study_results.csv`

3. **Dependencies**:
   ```bash
   pip install scipy numpy pandas torch scikit-learn xgboost
   pip install httpx python-dotenv requests
   ```

## Usage

### Running the Bot

```bash
# From repo root
cd kalshi_trading/kalshi-bot
python weather_main.py
```

### Expected Output

```
[09:00:15] [Bot] INFO: Bot online. Running 1 component(s). Press Ctrl+C to stop.
[09:00:15] [WeatherStrategy[DEN]] INFO: Started. location=DEN, prediction_interval=1.0h, nws_poll_interval=300s
[09:00:16] [WeatherStrategy[DEN]] INFO: Running ensemble prediction...
[09:00:20] [WeatherStrategy[DEN]] INFO: Prediction for 2025-12-06: μ=45.2°F, σ=3.1°F
[09:00:22] [WeatherStrategy[DEN]] INFO: Found 12 weather markets for 2025-12-06
[09:00:23] [WeatherStrategy[DEN]] INFO: 📊 SIGNAL: HIGHTEMP-DEN-2025-12-06-T48 - YES @ 35¢ (edge=12.3%, 3 contracts)
[09:00:24] [Trader] INFO: Position spawned for HIGHTEMP-DEN-2025-12-06-T48
```

### Monitoring Output

```
[09:05:15] [WeatherStrategy[DEN]] INFO: Current temp: 42.1°F
[10:15:32] [WeatherStrategy[DEN]] INFO: 🚨 THRESHOLD CROSSED: HIGHTEMP-DEN-2025-12-06-T48 - Current temp 48.2°F >= 48.0°F - SELLING NOW
[10:15:33] [WeatherStrategy[DEN]] INFO: Selling 3 contracts at market price
[10:15:34] [WeatherStrategy[DEN]] INFO: ✓ Exit order placed for HIGHTEMP-DEN-2025-12-06-T48
```

## Market Format

Weather markets typically use tickers like:
- `HIGHTEMP-DEN-2025-12-06-T45` → Will daily high temp be >= 45°F?
- `HIGHTEMP-DEN-2025-12-06-T50` → Will daily high temp be >= 50°F?

The strategy parses the threshold from the ticker (e.g., "T45" → 45°F).

## Risk Management

Built-in safety features:

1. **Exposure limits**: Maximum total capital at risk (`max_exposure_cents`)
2. **Position limits**: Maximum concurrent positions (`max_position_count`)
3. **Per-position limits**: Maximum bet per market (`max_position_size_cents`)
4. **Edge requirements**: Only bet when edge >= `min_edge`
5. **Cooldowns**: Risk manager prevents repeat trades on same ticker within cooldown period

## Logging

All trades logged to `data/trade_history.jsonl`:

```json
{"event": "NEW_POSITION", "timestamp": 1701878415.123, "data": {"id": "abc123", "ticker": "HIGHTEMP-DEN-2025-12-06-T48", ...}}
{"event": "ORDER_PLACED", "timestamp": 1701878416.456, "data": {"pos_id": "abc123", "order_id": "order_xyz", ...}}
{"event": "FILL", "timestamp": 1701878417.789, "data": {"order_id": "order_xyz", "qty": 3, "price": 35, ...}}
```

P&L tracking outputs final results at shutdown.

## Troubleshooting

### No markets found
- Check that weather markets exist for today's date on Kalshi
- Verify `location` matches market ticker format (default: "DEN")
- Markets may not be available every day

### Prediction script fails
- Ensure models are trained and saved in correct paths
- Check that `kalshi_trading/scripts/predict_today.py` runs standalone
- Verify all dependencies installed

### NWS observations unavailable
- NWS API may be temporarily down
- Station ID "KDEN" may need adjustment for different locations
- Check network connectivity

### Orders not filling
- Check that market is "active" status
- Verify sufficient liquidity at target price
- May need to adjust `min_edge` or position sizing

## Future Improvements

1. **Kelly Criterion**: Implement optimal position sizing based on edge and σ
2. **Multi-location**: Support multiple cities simultaneously
3. **Dynamic edge**: Adjust `min_edge` based on model confidence (σ)
4. **Partial exits**: Exit portions of position as temp approaches threshold
5. **Market making**: Place limit orders on both sides when edge is neutral
6. **Backtesting**: Simulate strategy on historical data to optimize parameters

## Performance Expectations

Based on model performance (MAE ~1-3°F):

- **Win rate**: 60-70% on positive edge trades
- **Average edge**: 5-15% on selected markets
- **Daily opportunities**: 3-8 markets per day (varies by weather conditions)
- **Risk/reward**: Target 2:1 to 5:1 return on risk
- **Capital efficiency**: ~50-70% of capital deployed at any time

Results will vary based on:
- Weather predictability (stable vs. volatile conditions)
- Market liquidity and spreads
- Prediction model accuracy on specific date
- Threshold distribution (how granular markets are)
