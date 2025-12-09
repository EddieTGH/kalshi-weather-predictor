# Ensemble & Betting System Architecture

**Branch**: `claude/ensemble-betting-model-01YQ9bjKWP8gyLpaAquovNhv`

## Overview

This document outlines the architecture for combining multiple weather prediction models into an ensemble and developing a betting decision system for Kalshi temperature markets.

---

## Current Model Performance

### Available Models

1. **Enhanced XGBoost**: 2.04°F MAE
   - Uses KDEN sensor data + professional forecasts + weather variables
   - Best overall performance
   - Location: `train_enhanced_model.py`

2. **Tuned Transformer**: 2.29°F MAE
   - Temporal transformer with optimized hyperparameters
   - Best config: d_model=32, nhead=8, layers=3, lr=0.0001
   - Location: `experiments/20251127_233553/`

3. **NWS XGBoost**: 2.65°F MAE
   - Uses KDEN sensor time series features
   - Handles F→C→F conversion errors
   - Location: `train_nws_model.py`

4. **Partner's XGBoost**: 4.76°F MAE (baseline)

---

## Phase 1: Ensemble Model

### Objective
Combine predictions from multiple models to achieve better accuracy and robustness than any single model.

### Directory Structure
```
ensemble/
├── __init__.py
├── ensemble_model.py       # Main ensemble model class
├── stacking_ensemble.py    # Stacking/meta-learner approach
├── weighted_ensemble.py    # Weighted average approach
├── generate_predictions.py # Generate predictions from all base models
└── train_ensemble.py       # Train and evaluate ensemble
```

### Ensemble Strategies to Implement

1. **Simple Weighted Average**
   - Weight models by inverse MAE
   - Fast, interpretable baseline

2. **Stacking with Meta-Learner**
   - Use base model predictions as features
   - Train meta-model (e.g., Ridge, XGBoost) to combine
   - Can learn non-linear combinations

3. **Adaptive Weighting**
   - Weight models based on recent performance
   - Handle distribution shifts over time

### Implementation Plan

**Step 1**: Generate Predictions
- Create script to generate predictions from all base models
- Store predictions with metadata (date, model, confidence)
- Use consistent train/validation/test splits

**Step 2**: Simple Ensemble
- Implement weighted average ensemble
- Optimize weights using validation set
- Compare to best single model

**Step 3**: Stacking Ensemble
- Train meta-learner on base model predictions
- Use cross-validation to prevent overfitting
- Evaluate on test set

**Step 4**: Ensemble Evaluation
- Compare all ensemble approaches
- Analyze when ensemble helps vs. hurts
- Measure diversity and correlation between models

---

## Phase 2: Betting Decision Model

### Objective
Convert temperature predictions into profitable betting decisions on Kalshi markets.

### Directory Structure
```
betting/
├── __init__.py
├── market_simulator.py     # Simulate Kalshi market dynamics
├── betting_strategy.py     # Core betting decision logic
├── kelly_criterion.py      # Optimal bet sizing
├── backtest.py            # Historical backtesting framework
└── risk_management.py     # Position limits and risk controls
```

### Key Considerations

1. **Prediction Uncertainty**
   - Models output point predictions, need uncertainty estimates
   - Use prediction intervals or ensemble disagreement
   - Bootstrap or quantile regression for confidence bands

2. **Market Efficiency**
   - Kalshi prices reflect market consensus
   - Need edge over market (better predictions)
   - Consider transaction costs and liquidity

3. **Bet Sizing**
   - Kelly Criterion for optimal allocation
   - Risk of ruin analysis
   - Position sizing based on confidence

4. **Market Types**
   - Binary (temp ≥ X°F): Yes/No
   - Range buckets (55-60°F, 60-65°F, etc.)
   - Need to convert MAE to win probability

### Implementation Plan

**Step 1**: Market Simulator
- Model Kalshi's temperature market structure
- Simulate market prices based on forecasts
- Include transaction costs and fees

**Step 2**: Convert Predictions to Probabilities
- Model prediction uncertainty (e.g., assume Gaussian error)
- Convert point prediction + uncertainty → probability
- Calibrate probabilities using historical data

**Step 3**: Betting Strategy
- Compare prediction probability to market price
- Identify +EV (expected value) opportunities
- Implement Kelly Criterion for bet sizing

**Step 4**: Backtesting Framework
- Simulate betting on historical data
- Track P&L, Sharpe ratio, max drawdown
- Analyze edge by market type and conditions

**Step 5**: Risk Management
- Maximum bet size limits
- Diversification across days/markets
- Stop-loss and bankroll management

---

## Phase 3: Integration & Production

### Objectives
- Create unified prediction pipeline
- Automate daily predictions and betting decisions
- Monitor performance and retrain models

### Components

1. **Prediction Pipeline**
   - Fetch latest KDEN observations
   - Generate predictions from all models
   - Combine via ensemble
   - Output prediction + confidence interval

2. **Decision Engine**
   - Fetch current Kalshi market prices
   - Calculate expected value
   - Generate betting recommendations
   - Apply risk limits

3. **Monitoring & Retraining**
   - Track prediction accuracy over time
   - Detect model degradation
   - Retrain models on fresh data
   - Update ensemble weights

---

## Success Metrics

### Ensemble Model
- **Target**: Beat Enhanced XGBoost (2.04°F MAE)
- **Stretch**: Achieve <2.00°F MAE
- **Reliability**: Consistent performance across seasons

### Betting Strategy
- **Positive Expected Value**: EV > 0 after fees
- **Sharpe Ratio**: >1.0 (good risk-adjusted returns)
- **Win Rate**: >55% on binary markets
- **Max Drawdown**: <20% of bankroll

---

## Code Quality Standards

1. **Clean Architecture**
   - Single responsibility principle
   - Clear interfaces between components
   - Type hints and docstrings

2. **Testing**
   - Unit tests for core logic
   - Integration tests for pipelines
   - Backtests as regression tests

3. **Documentation**
   - README in each directory
   - Inline comments for complex logic
   - Usage examples

4. **Reproducibility**
   - Fixed random seeds
   - Version all data and models
   - Log all experiments

---

## Next Steps

1. ✅ Create branch and directory structure
2. ⬜ Implement prediction generation from all base models
3. ⬜ Build simple weighted ensemble
4. ⬜ Build stacking ensemble
5. ⬜ Implement market simulator
6. ⬜ Convert predictions to probabilities
7. ⬜ Implement betting strategy with Kelly Criterion
8. ⬜ Build backtesting framework
9. ⬜ Run historical backtest and analyze results
10. ⬜ Integrate all components into production pipeline

---

## Notes

- Focus on getting a simple end-to-end system working first
- Iterate and improve based on backtest results
- Real-money betting requires additional validation and risk controls
- Consider paper trading before live deployment
