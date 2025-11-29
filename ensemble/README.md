# Ensemble Models with Predictive Distributions

This directory contains ensemble models for combining predictions from multiple base models, with full support for **predictive distributions** critical for Kalshi betting decisions.

## Overview

All ensemble models implement a unified interface that provides:
- **Point predictions**: `predict()`
- **Mean predictions**: `predict_mean()`
- **Uncertainty estimates**: `predict_std()`
- **Full distribution**: `predict_dist()` → (μ, σ)
- **Event probabilities**: `predict_probability(threshold)` → P(T ≥ threshold)
- **Calibrated probabilities**: `predict_probability_calibrated(threshold)`

This enables converting temperature forecasts into actionable Kalshi market predictions.

---

## Modules

### `ensemble_model.py`
Abstract base class defining the ensemble interface.

**Key Methods:**
```python
# Point prediction
y_pred = ensemble.predict(predictions_df)

# Distribution prediction
mu = ensemble.predict_mean(predictions_df)
sigma = ensemble.predict_std(predictions_df)
mu, sigma = ensemble.predict_dist(predictions_df)

# Event probability (assumes Gaussian)
# P(T_max >= 85°F)
prob = ensemble.predict_probability(predictions_df, threshold=85.0)

# Calibrated probability
ensemble.fit_calibration(val_predictions, val_actuals, thresholds=[75, 80, 85, 90])
prob_cal = ensemble.predict_probability_calibrated(test_predictions, threshold=85.0)
```

**Probability Computation:**
Assumes Gaussian predictive distribution: T_max ~ N(μ, σ²)

```
P(T_max >= threshold) = 1 - Φ(z)  where z = (threshold - μ) / σ
```

**Calibration:**
Maps raw probabilities to calibrated probabilities using isotonic regression or Platt scaling. Improves probability estimates by matching predicted probabilities to empirical frequencies.

---

### `weighted_ensemble.py`
Weighted ensemble that combines predictions using optimized weights.

**Weight Methods:**
- `optimize`: Minimize MAE on validation set (default)
- `inverse_mae`: Weight by inverse MAE (better models get more weight)
- `equal`: Equal weights for all models

**Uncertainty Estimation:**
Uses **law of total variance** to combine model uncertainties:

```
Var[ensemble] = E[Var[models]] + Var[E[models]]
              = Σ w_i σ_i² + Σ w_i μ_i² - μ_ensemble²
```

Where:
- `w_i`: weight for model i
- `σ_i`: std of model i (estimated from training residuals)
- `μ_i`: prediction from model i for a given sample
- `μ_ensemble`: weighted average prediction

**Example Usage:**
```python
from ensemble import WeightedEnsemble
import pandas as pd

# Suppose we have predictions from 3 models
predictions_df = pd.DataFrame({
    'enhanced_xgb': [82.3, 78.5, 90.1],
    'transformer': [83.1, 77.9, 89.5],
    'nws_xgb': [81.8, 78.8, 90.3]
})
actuals = pd.Series([82.0, 78.0, 90.0])

# Create and fit ensemble
ensemble = WeightedEnsemble(
    model_names=['enhanced_xgb', 'transformer', 'nws_xgb'],
    weight_method='optimize',
    min_std=0.5  # minimum uncertainty
)
ensemble.fit(predictions_df, actuals)

# Get learned weights
print(ensemble.get_weights())
# {'enhanced_xgb': 0.45, 'transformer': 0.35, 'nws_xgb': 0.20}

# Generate predictions with uncertainty
test_predictions = pd.DataFrame({
    'enhanced_xgb': [85.2],
    'transformer': [84.8],
    'nws_xgb': [85.5]
})

mu, sigma = ensemble.predict_dist(test_predictions)
print(f"Predicted: {mu[0]:.1f} ± {sigma[0]:.1f}°F")
# Predicted: 85.1 ± 1.2°F

# Calculate probability for Kalshi market
# "Will Denver max temp be >= 85°F?"
prob = ensemble.predict_probability(test_predictions, threshold=85.0)
print(f"P(T >= 85°F) = {prob[0]:.1%}")
# P(T >= 85°F) = 53.2%

# With calibration
ensemble.fit_calibration(
    val_predictions, val_actuals,
    thresholds=[75, 80, 85, 90],
    method='isotonic'
)
prob_cal = ensemble.predict_probability_calibrated(test_predictions, threshold=85.0)
print(f"Calibrated P(T >= 85°F) = {prob_cal[0]:.1%}")
# Calibrated P(T >= 85°F) = 48.7%
```

---

### `stacking_ensemble.py`
Stacking ensemble that uses a meta-learner to combine predictions.

**Features:**
- Trains a meta-model (default: Ridge regression) on base predictions
- Can optionally include original features
- Learns non-linear combinations
- Estimates uncertainty from meta-learner residuals

**Uncertainty Estimation:**
Uses constant std estimated from meta-learner residuals during training:

```
σ_ensemble = std(y_true - y_meta_pred)
```

**Example Usage:**
```python
from ensemble import StackingEnsemble
from sklearn.ensemble import GradientBoostingRegressor

# Create stacking ensemble with custom meta-learner
ensemble = StackingEnsemble(
    model_names=['enhanced_xgb', 'transformer', 'nws_xgb'],
    meta_learner=GradientBoostingRegressor(n_estimators=100),
    use_original_features=False,  # only use base model predictions
    min_std=0.5
)

# Fit on validation data
ensemble.fit(val_predictions, val_actuals)

# Get meta-learner feature importance
print(ensemble.get_feature_importance())
# {'enhanced_xgb': 0.52, 'transformer': 0.31, 'nws_xgb': 0.17}

# Generate predictions with uncertainty
mu, sigma = ensemble.predict_dist(test_predictions)
print(f"Predicted: {mu[0]:.1f} ± {sigma[0]:.1f}°F")
# Predicted: 85.3 ± 1.5°F

# Calculate probabilities for multiple thresholds
for threshold in [80, 85, 90]:
    prob = ensemble.predict_probability(test_predictions, threshold=threshold)
    print(f"P(T >= {threshold}°F) = {prob[0]:.1%}")
# P(T >= 80°F) = 99.8%
# P(T >= 85°F) = 58.3%
# P(T >= 90°F) = 0.4%
```

---

## Complete Workflow Example

### Step 1: Generate Base Model Predictions

```python
import pandas as pd

# Load your trained models
enhanced_xgb = load_model('models/enhanced_xgb.pkl')
transformer = load_model('models/transformer.pkl')
nws_xgb = load_model('models/nws_xgb.pkl')

# Generate predictions on validation set
val_predictions = pd.DataFrame({
    'enhanced_xgb': enhanced_xgb.predict(X_val),
    'transformer': transformer.predict(X_val),
    'nws_xgb': nws_xgb.predict(X_val)
})
```

### Step 2: Create and Fit Ensemble

```python
from ensemble import WeightedEnsemble

# Create ensemble
ensemble = WeightedEnsemble(
    model_names=['enhanced_xgb', 'transformer', 'nws_xgb'],
    weight_method='optimize',
    min_std=0.5
)

# Fit on validation set
ensemble.fit(val_predictions, y_val)

print(f"Ensemble MAE: {ensemble.evaluate(val_predictions, y_val)['mae']:.2f}°F")
```

### Step 3: Fit Calibration (Optional but Recommended)

```python
# Calibrate probabilities using validation set
thresholds = list(range(50, 100, 5))  # 50°F, 55°F, ..., 95°F
ensemble.fit_calibration(
    val_predictions,
    y_val,
    thresholds=thresholds,
    method='isotonic'
)
```

### Step 4: Generate Test Predictions

```python
# Generate test predictions
test_predictions = pd.DataFrame({
    'enhanced_xgb': enhanced_xgb.predict(X_test),
    'transformer': transformer.predict(X_test),
    'nws_xgb': nws_xgb.predict(X_test)
})

# Get full predictive distribution
mu, sigma = ensemble.predict_dist(test_predictions)

# Evaluate
test_mae = ensemble.evaluate(test_predictions, y_test)['mae']
print(f"Test MAE: {test_mae:.2f}°F")
```

### Step 5: Convert to Kalshi Market Probabilities

```python
# For each day, compute probabilities for relevant thresholds
for i in range(len(test_predictions)):
    print(f"\nDay {i+1}: Predicted {mu[i]:.1f} ± {sigma[i]:.1f}°F")

    for threshold in [75, 80, 85, 90]:
        # Raw probability
        prob_raw = ensemble.predict_probability(
            test_predictions.iloc[[i]],
            threshold=threshold
        )[0]

        # Calibrated probability (if calibration fitted)
        prob_cal = ensemble.predict_probability_calibrated(
            test_predictions.iloc[[i]],
            threshold=threshold
        )[0]

        print(f"  P(T >= {threshold}°F): {prob_raw:.1%} (raw), {prob_cal:.1%} (calibrated)")
```

---

## Understanding Predictive Distributions

### Why Distributions Matter for Betting

**Point predictions alone are insufficient** for optimal betting because:

1. **Uncertainty quantification**: A prediction of 85°F with ±0.5°F uncertainty is very different from 85°F with ±3°F uncertainty
2. **Kelly Criterion**: Optimal bet sizing requires knowing both edge and uncertainty
3. **Risk management**: High-uncertainty predictions should have smaller position sizes
4. **Calibration**: Raw probabilities from models are often miscalibrated

### Gaussian Assumption

We model the predictive distribution as:

```
T_max ~ N(μ, σ²)
```

This is reasonable because:
- Temperature prediction errors are approximately normal
- Simple to work with (closed-form CDF)
- Sufficient for threshold probability calculations
- Can be improved with empirical calibration

### From Distribution to Probability

For threshold-based Kalshi markets:

```python
def predict_probability(mu, sigma, threshold):
    """P(T_max >= threshold)"""
    z = (threshold - mu) / sigma
    return 1 - norm.cdf(z)
```

Example:
- Predicted: μ = 85°F, σ = 2°F
- Threshold: 85°F
- z = (85 - 85) / 2 = 0
- P(T ≥ 85°F) = 1 - Φ(0) = 1 - 0.5 = **50%**

### Calibration Improves Probabilities

Raw probabilities often don't match empirical frequencies. Calibration fixes this:

**Before Calibration:**
```
Model says 70% → Actually happens 65% of the time
Model says 50% → Actually happens 50% of the time
Model says 30% → Actually happens 38% of the time
```

**After Isotonic Calibration:**
```
Model says 70% → Calibrated to 65%
Model says 50% → Stays 50%
Model says 30% → Calibrated to 38%
```

This dramatically improves betting performance!

---

## Performance Goals

### Ensemble Model
- **Target**: Beat Enhanced XGBoost (2.04°F MAE)
- **Stretch**: Achieve <2.00°F MAE
- **Reliability**: Consistent performance across seasons
- **Calibration**: Brier score <0.15 on threshold probabilities

### Integration with Betting
- Ensemble provides (μ, σ) → convert to P(T ≥ threshold)
- Decision model uses P_model vs P_market to find +EV opportunities
- Kelly Criterion uses both edge and uncertainty for bet sizing

---

## Advanced Topics

### Modeling Seasonal Variance

Temperature prediction errors vary by season. Consider:

```python
# Seasonal uncertainty adjustment
base_std = ensemble.predict_std(predictions)
seasonal_factor = get_seasonal_factor(date, location='KDEN')
adjusted_std = base_std * seasonal_factor
```

### Model Disagreement as Uncertainty Signal

When models disagree, increase uncertainty:

```python
# Measure disagreement
model_preds = predictions_df.values
disagreement = np.std(model_preds, axis=1)

# Inflate uncertainty when models disagree
sigma_adjusted = np.sqrt(sigma**2 + (0.5 * disagreement)**2)
```

### Non-Gaussian Tails

For extreme temperatures, Gaussian assumption may fail. Consider:

```python
# Use empirical distribution for tail probabilities
if abs(threshold - mu) > 2 * sigma:
    prob = empirical_tail_probability(threshold, historical_errors)
else:
    prob = gaussian_probability(mu, sigma, threshold)
```

---

## Next Steps

1. ✅ Implement predictive distributions in all ensembles
2. ⬜ Generate predictions from all base models
3. ⬜ Test weighted vs stacking ensemble on validation set
4. ⬜ Fit probability calibration
5. ⬜ Evaluate calibration quality (reliability diagrams, Brier score)
6. ⬜ Build decision model using ensemble probabilities
7. ⬜ Integrate with Kelly Criterion for bet sizing
8. ⬜ Backtest full betting strategy

---

## References

- **Law of Total Variance**: Used in weighted ensemble uncertainty
- **Isotonic Regression**: Non-parametric calibration method
- **Platt Scaling**: Logistic calibration method
- **Kelly Criterion**: Optimal bet sizing given edge and odds
- **Brier Score**: Proper scoring rule for probability forecasts
