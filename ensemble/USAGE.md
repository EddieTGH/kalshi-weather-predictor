# Ensemble Usage Guide

Quick guide to generate predictions and train ensemble models.

## Step 1: Generate Base Model Predictions

```bash
python ensemble/generate_predictions.py
```

This script:
- Loads your trained models (Enhanced XGBoost, NWS XGBoost, Transformer)
- Generates predictions on train/val/test splits
- Saves predictions to `ensemble/base_model_predictions.csv`

**Requirements:**
- Trained models from `train_enhanced_model.py`, `train_nws_model.py`, `run_hyperparameter_tuning.py`
- Training data in `data/` directory

## Step 2: Train and Evaluate Ensembles

```bash
python ensemble/train_ensemble.py
```

This script:
- Loads base model predictions
- Trains multiple ensemble configurations:
  - Weighted ensembles (optimize, inverse_mae, equal)
  - Stacking ensembles (Ridge, GBM meta-learners)
- Evaluates predictive distributions (μ, σ)
- Tests probability predictions for Kalshi thresholds
- Fits probability calibration
- Saves best ensemble to `ensemble/best_ensemble.pkl`

**Outputs:**
- `ensemble/ensemble_results.csv`: Performance of all ensembles
- `ensemble/best_ensemble.pkl`: Best performing ensemble
- Console output with detailed metrics and probabilities

## Expected Results

**Baselines:**
- Partner's XGBoost: 4.76°F MAE
- Your NWS XGBoost: 2.65°F MAE
- Enhanced XGBoost: 2.04°F MAE
- Tuned Transformer: 2.29°F MAE

**Ensemble Target:**
- **Goal**: Beat Enhanced XGBoost (< 2.04°F MAE)
- **Stretch**: Achieve < 2.00°F MAE

## Using the Ensemble for Predictions

```python
import pickle
import pandas as pd

# Load best ensemble
with open('ensemble/best_ensemble.pkl', 'rb') as f:
    ensemble = pickle.load(f)

# Get predictions (assuming you have base model predictions)
predictions_df = pd.DataFrame({
    'enhanced_xgb': [85.2],
    'transformer': [84.8],
    'nws_xgb': [85.5]
})

# Get predictive distribution
mu, sigma = ensemble.predict_dist(predictions_df)
print(f"Predicted: {mu[0]:.1f} ± {sigma[0]:.1f}°F")

# Get probability for Kalshi market
# "Will Denver max temp be >= 85°F?"
prob = ensemble.predict_probability(predictions_df, threshold=85.0)
print(f"P(T >= 85°F) = {prob[0]:.1%}")

# Get calibrated probability (better for betting)
prob_cal = ensemble.predict_probability_calibrated(predictions_df, threshold=85.0)
print(f"Calibrated P(T >= 85°F) = {prob_cal[0]:.1%}")
```

## Next Steps

After training ensembles, you can:

1. **Build Decision Model**: Use ensemble probabilities as features
2. **Integrate Kelly Criterion**: Optimal bet sizing with uncertainty
3. **Backtest Strategy**: Test on historical Kalshi markets
4. **Deploy to Production**: Daily predictions → betting decisions

See `ENSEMBLE_BETTING_PLAN.md` for complete pipeline.
