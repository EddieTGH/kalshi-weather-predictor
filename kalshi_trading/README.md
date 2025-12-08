# Kalshi Trading System

Supervised ML system for making profitable trading decisions on Kalshi temperature markets using ensemble weather predictions.

## System Architecture

```
Ensemble Predictions (μ, σ)
        ↓
    Kalshi Markets (prices, volume)
        ↓
    Feature Builder (merge + engineer)
        ↓
    Decision Model (XGBoost 2-stage)
        ↓
    Trading Decisions (buy/skip, bet size)
```

## Installation

```bash
# Install dependencies
pip install requests pandas numpy scipy scikit-learn xgboost

# Set up Kalshi credentials
export KALSHI_EMAIL="your@email.com"
export KALSHI_PASSWORD="your_password"
```

## Quick Start

### 1. Test Kalshi API Connection

```python
from kalshi_trading.data import KalshiAPI

# Connect to demo environment
api = KalshiAPI(demo=True)

# Get today's KDEN markets
markets = api.get_weather_markets(location='KDEN')

for m in markets:
    print(f"{m['ticker']}: {m.get('threshold_lower')}-{m.get('threshold_upper')}°F @ ${m.get('yes_price', 'N/A')}")
```

### 2. Calculate Ensemble Probabilities

```python
# Your ensemble prediction
ensemble_mu = 87.2
ensemble_sigma = 1.0

# For each market, calculate probability
for m in markets:
    p_model = api.calculate_ensemble_probability(
        mu=ensemble_mu,
        sigma=ensemble_sigma,
        threshold_lower=m['threshold_lower'],
        threshold_upper=m['threshold_upper']
    )

    p_market = m.get('yes_price', 0.5)
    edge = p_model - p_market

    print(f"{m['ticker']}: Edge = {edge:+.1%}")
```

### 3. Collect Historical Training Data

```python
from kalshi_trading.data import KalshiAPI, HistoricalDataCollector
from datetime import datetime, timedelta

# Initialize
api = KalshiAPI(demo=True)
collector = HistoricalDataCollector(
    kalshi_api=api,
    ensemble_model_path='ensemble/best_ensemble.pkl'
)

# Collect last 90 days
training_data = collector.collect_complete_training_data(
    location='KDEN',
    start_date='2024-09-01',
    end_date='2024-11-29',
    save=True
)

print(f"Collected {len(training_data)} training examples")
```

## Market Types

Kalshi temperature markets come in three types:

### 1. Range Markets (Most Common)
```
"Will KDEN max temp be 84-85°F?"
- threshold_lower = 84
- threshold_upper = 85
- P(yes) = P(84 ≤ T < 85) = CDF(85) - CDF(84)
```

### 2. Upper Tail
```
"Will KDEN max temp be ≥88°F?"
- threshold_lower = 88
- threshold_upper = None
- P(yes) = P(T ≥ 88) = 1 - CDF(88)
```

### 3. Lower Tail
```
"Will KDEN max temp be <84°F?"
- threshold_lower = None
- threshold_upper = 84
- P(yes) = P(T < 84) = CDF(84)
```

## Probability Calculations

Given ensemble prediction (μ, σ), calculate market probabilities:

```python
from scipy.stats import norm

def calc_prob_range(mu, sigma, lower, upper):
    """P(lower ≤ T < upper)"""
    return norm.cdf(upper, mu, sigma) - norm.cdf(lower, mu, sigma)

def calc_prob_upper_tail(mu, sigma, threshold):
    """P(T ≥ threshold)"""
    return 1 - norm.cdf(threshold, mu, sigma)

def calc_prob_lower_tail(mu, sigma, threshold):
    """P(T < threshold)"""
    return norm.cdf(threshold, mu, sigma)
```

## Daily Trading Workflow

```python
# Morning: Run ensemble prediction (ONCE)
ensemble_pred = ensemble.predict(morning_features)
mu, sigma = ensemble_pred['mu'], ensemble_pred['sigma']

# Fetch all markets for today
markets = api.get_weather_markets(location='KDEN')

# Evaluate each market
decisions = []
for market in markets:
    # Calculate ensemble probability for THIS market
    p_model = api.calculate_ensemble_probability(
        mu=mu,
        sigma=sigma,
        threshold_lower=market['threshold_lower'],
        threshold_upper=market['threshold_upper']
    )

    # Compare to market price
    p_market = market['yes_price']
    edge = p_model - p_market

    # Build features (to be implemented)
    features = build_features(ensemble_pred, market, ...)

    # Run decision model (to be implemented)
    decision = decision_model.predict(features)

    if decision['action'] == 'buy' and edge > 0.02:
        decisions.append({
            'ticker': market['ticker'],
            'bet_size': decision['bet_size_fraction'],
            'edge': edge
        })
```

## Data Collection Status

### Available Data Sources
- ✅ **Ensemble predictions**: ensemble/best_ensemble.pkl
- ✅ **Weather observations**: data/enhanced_training_data.csv
- 🔄 **Kalshi markets**: Need to collect historical data
- ⏳ **Features**: Need to build FeatureBuilder class
- ⏳ **Decision model**: Need to train

### Next Steps
1. Collect 90+ days of historical Kalshi market data
2. Build FeatureBuilder to merge ensemble + market data
3. Train two-stage decision model
4. Backtest on historical data
5. Deploy for live trading

## File Structure

```
kalshi_trading/
├── data/
│   ├── kalshi_api.py              # API wrapper
│   ├── historical_collector.py    # Training data collection
│   └── historical/                # Collected data storage
│       ├── market_history_*.csv
│       ├── actual_outcomes_*.csv
│       └── training_data_*.csv
│
├── features/                       # [TO BE BUILT]
│   ├── feature_builder.py
│   └── ...
│
├── models/                         # [TO BE BUILT]
│   ├── decision_model.py
│   └── ...
│
└── trading/                        # [TO BE BUILT]
    ├── decision_engine.py
    └── ...
```

## Example: Complete Training Data Collection

```python
# Run this to collect training data
from kalshi_trading.data import KalshiAPI, HistoricalDataCollector

# Initialize API with credentials
api = KalshiAPI(
    email='your@email.com',
    password='your_password',
    demo=True  # Start with demo
)

# Create collector
collector = HistoricalDataCollector(
    kalshi_api=api,
    ensemble_model_path='ensemble/best_ensemble.pkl'
)

# Collect 90 days of data
training_data = collector.collect_complete_training_data(
    location='KDEN',
    start_date='2024-09-01',
    end_date='2024-11-29',
    save=True
)

# Output: kalshi_trading/data/historical/training_data_KDEN_2024-09-01_to_2024-11-29.csv
```

## FAQ

**Q: How do I handle multiple markets per day?**
A: Run ensemble ONCE per day, then evaluate EACH market separately using the same (μ, σ) but different thresholds.

**Q: What if I don't have Kalshi API access yet?**
A: Use demo mode for testing. The API structure is the same, just with simulated markets.

**Q: How do I get ensemble predictions for historical dates?**
A: You'll need to retroactively run your ensemble on historical weather data to generate training features.

**Q: What's the minimum training data needed?**
A: Aim for 500+ labeled market examples across different temperature ranges and market conditions.
