# Betting Strategy Module

This directory contains tools for converting temperature predictions into profitable betting decisions on Kalshi markets.

## Modules

### `kelly_criterion.py`
Implements the Kelly Criterion for optimal bet sizing.

**Key Functions:**
- `calculate_kelly_fraction()`: Calculate optimal bet fraction
- `calculate_bet_size()`: Calculate dollar amount to bet
- `calculate_edge()`: Calculate expected edge
- `should_bet()`: Determine if bet is +EV

**RiskManager Class:**
- Maximum bet size limits
- Daily risk limits
- Bankroll fraction limits

**Usage:**
```python
from betting import KellyCriterion

# Calculate if we should bet
win_prob = 0.65  # Model predicts 65% chance
market_price = 0.55  # Market trading at 55 cents
edge = KellyCriterion.calculate_edge(win_prob, market_price)
print(f"Edge: {edge:.2%}")  # 10% edge

# Calculate bet size
bet_size = KellyCriterion.calculate_bet_size(
    bankroll=10000,
    win_prob=0.65,
    market_price=0.55,
    fractional=True  # Use quarter-Kelly
)
print(f"Bet: ${bet_size:.2f}")
```

### `market_simulator.py` (TODO)
Simulates Kalshi temperature market dynamics.

### `betting_strategy.py` (TODO)
Core betting decision logic.

### `backtest.py` (TODO)
Historical backtesting framework.

### `risk_management.py` (TODO)
Position limits and risk controls.

## Kalshi Market Structure

Kalshi offers binary markets on temperature outcomes:

1. **Binary Markets**: Will temp be ≥ X°F?
   - Trade between $0.00 - $1.00
   - Resolves to $1.00 if Yes, $0.00 if No
   - Price represents market probability

2. **Range Markets**: Will temp be in range?
   - e.g., 55-60°F, 60-65°F, etc.
   - Multiple contracts per day

## Converting Predictions to Probabilities

Given a point prediction and uncertainty estimate, we need to calculate P(temp ≥ threshold).

**Approach 1: Gaussian Error Model**
```python
from scipy.stats import norm

def predict_probability(prediction, mae, threshold):
    """
    Assume prediction error follows Normal(0, mae)
    """
    z = (threshold - prediction) / mae
    prob_above = 1 - norm.cdf(z)
    return prob_above
```

**Approach 2: Historical Calibration**
Use historical prediction errors to build empirical distribution.

## Betting Strategy Workflow

1. **Get Prediction**: Ensemble model predicts temperature + uncertainty
2. **Convert to Probability**: Calculate P(temp ≥ threshold) for each market
3. **Fetch Market Prices**: Get current Kalshi market prices
4. **Calculate Edge**: Compare prediction probability to market price
5. **Size Bet**: Use Kelly Criterion if edge > minimum threshold
6. **Apply Risk Limits**: Ensure bet meets risk management rules
7. **Execute**: Place bet if all criteria met

## Success Metrics

- **Expected Value (EV)**: Must be positive after fees
- **Sharpe Ratio**: Target > 1.0
- **Win Rate**: Target > 55% on binary markets
- **Max Drawdown**: Keep < 20% of bankroll
- **ROI**: Target > 15% annually

## Risk Management Rules

1. **Never bet > 10% of bankroll on single bet**
2. **Use fractional Kelly (0.25x) for safety**
3. **Require minimum 2% edge to bet**
4. **Limit total daily risk**
5. **Diversify across days and market types**
6. **Stop trading after large drawdowns**

## Backtesting Requirements

- Use out-of-sample data only
- Account for transaction costs (Kalshi fees)
- Simulate realistic market prices
- Track full P&L and risk metrics
- Test robustness across seasons
