# Ensemble Models

This directory contains ensemble models for combining predictions from multiple base models.

## Modules

### `ensemble_model.py`
Abstract base class defining the ensemble interface. All ensemble models inherit from `EnsembleModel`.

### `weighted_ensemble.py`
Weighted ensemble that combines predictions using optimized weights.

**Weight Methods:**
- `optimize`: Minimize MAE on validation set
- `inverse_mae`: Weight by inverse MAE (better models get more weight)
- `equal`: Equal weights for all models

**Usage:**
```python
from ensemble import WeightedEnsemble

# Create ensemble
ensemble = WeightedEnsemble(
    model_names=['enhanced_xgb', 'transformer', 'nws_xgb'],
    weight_method='optimize'
)

# Fit on validation data
ensemble.fit(val_predictions, val_actuals)

# Get learned weights
print(ensemble.get_weights())

# Generate predictions
test_preds = ensemble.predict(test_predictions)
```

### `stacking_ensemble.py`
Stacking ensemble that uses a meta-learner to combine predictions.

**Features:**
- Trains a meta-model (default: Ridge regression) on base predictions
- Can optionally include original features
- Learns non-linear combinations

**Usage:**
```python
from ensemble import StackingEnsemble
from sklearn.ensemble import GradientBoostingRegressor

# Create stacking ensemble with custom meta-learner
ensemble = StackingEnsemble(
    model_names=['enhanced_xgb', 'transformer', 'nws_xgb'],
    meta_learner=GradientBoostingRegressor(),
    use_original_features=False
)

# Fit on validation data
ensemble.fit(val_predictions, val_actuals)

# Generate predictions
test_preds = ensemble.predict(test_predictions)

# Get feature importance
print(ensemble.get_feature_importance())
```

## Workflow

1. **Generate base model predictions** on train/val/test sets
2. **Create ensemble** with desired models and configuration
3. **Fit ensemble** on validation set
4. **Evaluate** on test set
5. **Compare** to best single model

## Performance Goals

- Beat Enhanced XGBoost (2.04°F MAE)
- Achieve consistent performance across seasons
- Improve robustness to distribution shifts
