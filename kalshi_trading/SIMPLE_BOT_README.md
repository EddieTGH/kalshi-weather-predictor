## Simplified Weather Betting Bot

**Production-ready bot optimized for reliability and simplicity.**

### Overview

This bot runs once per day:
1. **11:00 AM**: Runs ensemble prediction for today
2. **11:01 AM**: Places all bets using Kelly criterion
3. **Every 5 min**: Monitors NWS observations
4. **Auto-exit**: Sells YES positions when temp crosses threshold

### Why Simplified?

The full `weather_strategy.py` runs predictions hourly, which can fail at certain times of day when the ensemble model struggles. This simplified version:

✅ **Runs prediction ONCE at 11 AM** - Most reliable time
✅ **Places all bets at once** - No re-evaluation complexity
✅ **Simple monitoring loop** - Just check temp and exit positions
✅ **Comprehensive logging** - Easy frontend integration
✅ **Kelly criterion** - Optimal bet sizing

### Quick Start

```bash
cd kalshi_trading/kalshi-bot

# Set up API credentials (one-time)
echo "KALSHI_API_KEY=your_key" > .env
echo "KALSHI_PRIVATE_KEY_PATH=secrets/private_key.pem" >> .env

# Run the bot
python simple_weather_main.py
```

### Expected Output

```
🤖 SIMPLIFIED WEATHER BETTING BOT
================================================================================

[11:00:15] [SimpleWeatherStrategy[DEN]] INFO: ⏰ 11:00 - Running daily prediction...
[11:00:20] [SimpleWeatherStrategy[DEN]] INFO: ✅ Prediction: 2025-12-06 → μ=45.2°F, σ=3.1°F
[11:00:22] [SimpleWeatherStrategy[DEN]] INFO: 📊 Found 12 markets for 2025-12-06
[11:00:23] [SimpleWeatherStrategy[DEN]] INFO: 📊 BUY YES: HIGHTEMP-DEN-2025-12-06-T48 @ 72¢ (edge=13.3%, Kelly=0.67%, 2 contracts)
[11:00:24] [SimpleWeatherStrategy[DEN]] INFO: 📊 BUY NO: HIGHTEMP-DEN-2025-12-06-T38 @ 88¢ (edge=8.2%, Kelly=0.41%, 1 contract)
[11:00:26] [SimpleWeatherStrategy[DEN]] INFO: ✅ Betting complete. Placed 5 positions.

[11:05:00] [SimpleWeatherStrategy[DEN]] INFO: 🌡️  Current temp: 42.1°F
[14:35:00] [SimpleWeatherStrategy[DEN]] INFO: 🚨 THRESHOLD CROSSED: HIGHTEMP-DEN-2025-12-06-T48 - Temp 48.2°F >= 48.0°F - SELLING
[14:35:01] [SimpleWeatherStrategy[DEN]] INFO: ✅ Exit order placed: HIGHTEMP-DEN-2025-12-06-T48
```

---

## Configuration

Edit `simple_weather_main.py` to adjust:

```python
bot = Bot(
    max_exposure_cents=5000,  # $50 total capital at risk
    max_position_count=10,    # Max 10 concurrent positions
    verbosity=1               # 0=minimal, 1=normal, 2=verbose
)

bot.add(SimplifiedWeatherStrategy(
    location="DEN",                      # Denver markets
    prediction_hour=11,                  # Run at 11 AM
    nws_poll_interval_seconds=300,       # Poll every 5 minutes
    min_edge=0.05,                       # 5% minimum edge
    kelly_multiplier=0.25,               # Quarter-Kelly (safer)
    max_bet_per_market_cents=200,        # Max $2.00 per market
    verbosity=1
))
```

---

## Kelly Criterion Bet Sizing

The bot uses the Kelly Criterion to optimally size bets:

### Formula

```
Kelly Fraction = (100 * p - price) / (100 - price)
```

Where:
- `p` = model probability (from ensemble)
- `price` = market price in cents

### Example

**Market**: HIGHTEMP-DEN-2025-12-06-T48 (Will temp be ≥ 48°F?)
**Prediction**: μ=45.2°F, σ=3.1°F
**Model Probability**: P(temp ≥ 48) = 18.2%
**Market Price**: YES @ 72¢

**Calculation**:
```
Kelly = (100 * 0.182 - 72) / (100 - 72)
      = (18.2 - 72) / 28
      = -1.92

Kelly is negative → NO EDGE → SKIP
```

**Alternative Market**: YES @ 12¢
```
Kelly = (100 * 0.182 - 12) / (100 - 12)
      = (18.2 - 12) / 88
      = 0.0705 (7.05% of bankroll)
```

### Quarter-Kelly Safety

Full Kelly maximizes growth but has high variance. We use **quarter-Kelly** (0.25x) to reduce risk:

```
Bet Size = Bankroll × Kelly × 0.25
```

If bankroll = $50 (5000¢) and Kelly = 7.05%:
```
Bet Size = 5000 × 0.0705 × 0.25 = 88 cents
```

### Caps

- **Per-market cap**: $2.00 (200¢)
- **Total exposure cap**: $50.00 (5000¢)

---

## Frontend Integration

All data logged to `frontend_data/` directory in structured JSON format.

### Files

#### 1. `predictions.jsonl` (append-only)
```json
{"timestamp": 1701878415.123, "iso_time": "2025-12-06T11:00:15", "target_date": "2025-12-06", "mu": 45.2, "sigma": 3.1, "models": {}}
```

#### 2. `observations.jsonl` (append-only)
```json
{"timestamp": 1701878700.456, "iso_time": "2025-12-06T11:05:00", "temperature_f": 42.1, "station": "KDEN"}
```

#### 3. `signals.jsonl` (append-only)
```json
{
  "timestamp": 1701878423.789,
  "iso_time": "2025-12-06T11:00:23",
  "ticker": "HIGHTEMP-DEN-2025-12-06-T48",
  "side": "yes",
  "threshold": 48.0,
  "model_prob": 0.182,
  "market_prob": 0.72,
  "edge": -0.538,
  "kelly_fraction": 0.0,
  "bet_size_cents": 0,
  "count": 0,
  "decision": "NO_EDGE"
}
```

**Decisions**: `"BUY"`, `"NO_EDGE"`, `"KELLY_ZERO"`, `"SKIP"`

#### 4. `active_positions.json` (overwritten)
```json
{
  "timestamp": 1701878426.123,
  "iso_time": "2025-12-06T11:00:26",
  "positions": [
    {
      "ticker": "HIGHTEMP-DEN-2025-12-06-T48",
      "side": "yes",
      "threshold": 48.0,
      "entry_price": 72,
      "entry_time": 1701878423.789,
      "count": 2,
      "current_price": 75,
      "unrealized_pnl_cents": 6
    }
  ]
}
```

#### 5. `position_history.jsonl` (append-only)
```json
{
  "timestamp": 1701892501.456,
  "iso_time": "2025-12-06T14:35:01",
  "ticker": "HIGHTEMP-DEN-2025-12-06-T48",
  "side": "yes",
  "threshold": 48.0,
  "entry_price": 72,
  "exit_price": 1,
  "count": 2,
  "entry_time": 1701878423.789,
  "exit_time": 1701892501.456,
  "hold_duration_seconds": 14077,
  "realized_pnl_cents": 54,
  "exit_reason": "THRESHOLD_CROSSED"
}
```

**Exit reasons**: `"THRESHOLD_CROSSED"`, `"MANUAL"`, `"EXPIRED"`, `"STOP_LOSS"`

#### 6. `config.json` (overwritten)
```json
{
  "timestamp": 1701878400.000,
  "iso_time": "2025-12-06T11:00:00",
  "config": {
    "location": "DEN",
    "prediction_hour": 11,
    "nws_poll_interval_seconds": 300,
    "min_edge": 0.05,
    "kelly_multiplier": 0.25,
    "max_bet_per_market_cents": 200
  }
}
```

#### 7. `pnl.json` (overwritten)
```json
{
  "timestamp": 1701892501.456,
  "iso_time": "2025-12-06T14:35:01",
  "total_realized_pnl_cents": 120,
  "total_unrealized_pnl_cents": 15,
  "total_pnl_cents": 135,
  "total_trades": 3,
  "winning_trades": 2,
  "losing_trades": 1,
  "win_rate": 0.667
}
```

---

## Frontend UI Components

Your partner can build:

### 1. **Prediction Display**
- Show today's prediction: μ ± σ
- Timestamp of last prediction
- Normal distribution visualization

### 2. **Live Temperature Stream**
- Real-time NWS observations (every 5 min)
- Line chart of temp throughout day
- Highlight when thresholds are crossed

### 3. **Active Positions Table**
| Ticker | Side | Threshold | Entry | Count | Current | P&L | Action |
|--------|------|-----------|-------|-------|---------|-----|--------|
| HIGHTEMP-...-T48 | YES | 48°F | 72¢ | 2 | 75¢ | +6¢ | [Sell] |

### 4. **Trade History**
- Today's completed trades
- Filter by win/loss
- Show exit reasons

### 5. **P&L Dashboard**
- Total P&L (realized + unrealized)
- Win rate
- Number of trades
- Daily P&L chart

### 6. **Configuration Panel**
Live controls to update:
- Max exposure
- Prediction hour
- NWS poll interval
- Min edge
- Kelly multiplier
- Max bet per market

(Write changes to `config.json`, bot hot-reloads config)

### 7. **Signal Log**
- Stream of all market evaluations
- Show BUY vs SKIP decisions
- Filter by edge, Kelly fraction

---

## Daily Workflow

### Morning (11:00 AM)
1. Bot runs ensemble prediction
2. Evaluates all available markets
3. Places 5-15 bets (depending on opportunities)
4. Logs everything to frontend_data/

### Throughout Day (11:05 AM - 11:59 PM)
1. Polls NWS every 5 minutes
2. Logs observations
3. Checks if any YES positions crossed threshold
4. Exits positions automatically
5. Updates active_positions.json

### Midnight
1. Resets prediction flag
2. Ready for next day

---

## Testing

### Dry Run (Demo API)

Edit `src/bot.py` line 132:
```python
# Change from production to demo
api_url = "https://demo-api.kalshi.co/trade-api/v2"
ws_url = "wss://demo-api.kalshi.co/trade-api/ws/v2"
```

Use demo credentials and test without real money.

### Manual Prediction Test

```bash
# Test if prediction works at current time
cd ~/Desktop/kalshi-weather-predictor
python kalshi_trading/scripts/predict_today.py
```

If this works, the bot will work.

---

## Troubleshooting

### Bot doesn't place bets
- Check: Did prediction run successfully?
- Check: Are there active markets for today?
- Check: Do any markets have edge >= 5%?
- Look at `signals.jsonl` for decision reasons

### Prediction fails at 11 AM
- Try running `predict_today.py` manually
- If it fails, try changing `prediction_hour` to 12 or 13
- Ensemble model works best mid-day

### No temperature observations
- Check NWS station KDEN is online
- Verify network connectivity
- Check `observations.jsonl` for error messages

### Positions not exiting on threshold cross
- Verify temp is actually >= threshold in observations
- Check that position is YES side (NO positions don't auto-exit)
- Look for errors in bot logs

---

## Performance Expectations

Based on quarter-Kelly with 5% min edge:

- **Bets per day**: 3-10 positions
- **Capital deployed**: 30-60% of max exposure
- **Average hold time**: 2-6 hours
- **Win rate**: 55-70% (depends on model accuracy)
- **Daily return**: -2% to +8% (high variance on small sample)

**Important**: Results are probabilistic. Some days will lose money. Kelly criterion optimizes for long-term growth, not daily consistency.

---

## Next Steps

1. **Run on demo API** - Test for 1-2 days
2. **Monitor frontend_data/** - Verify logging works
3. **Build frontend** - Use logged data
4. **Switch to production** - Once confident
5. **Increase capital** - Start small ($10-50), scale up

Good luck! 🚀
