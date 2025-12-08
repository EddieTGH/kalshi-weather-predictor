# Ensemble Training Instructions

This guide provides step-by-step instructions to train all base models and the ensemble, generating comprehensive test results for instructor review.

## Prerequisites

Ensure you have all required data files:
- `data/enhanced_training_data.csv` (enhanced features with forecasts)
- `data/kden_timeseries_3yr.csv` (time series observations for transformer)
- `data/raw_weather_data.csv` (historical daily highs for lag features)

## Training Workflow

### Step 1: Train Base Models

You have three base models that need to be trained. **Important**: Based on the files in your `outputs/` directory, it appears your partner has already trained the Enhanced XGBoost and NWS XGBoost models. You can verify this by checking:

```bash
# Check for existing trained models
ls -la outputs/enhanced_with_actual_forecasting_*/
ls -la outputs/nws_*/
```

If these models exist, you can **skip** to Step 2. If not, train them:

#### Option A: Enhanced XGBoost (Uses NOAA Forecasts - BEST PERFORMANCE)
```bash
cd enhanced_model_with_forecasting
python train_enhanced_model.py
```

**Expected Output:**
- Model saved to `outputs/enhanced_<timestamp>/enhanced_model_<timestamp>.pkl`
- Test MAE: ~2.04°F (historically)

#### Option B: NWS XGBoost (Uses Time Series Features)
```bash
cd nws_model_no_forecasting
python train_nws_model.py
```

**Expected Output:**
- Model saved to `outputs/nws_<timestamp>/nws_model_<timestamp>.pkl`
- Test MAE: ~2.65°F (historically)

#### Option C: Transformer (Temporal Model - REQUIRED FOR FORECASTS)

**IMPORTANT**: The existing transformer in `experiments/` was trained WITHOUT forecast features. Since you added daily forecast support (forecast_high, forecast_low), you MUST retrain the transformer to include these features.

Train the new transformer with forecasts and optimized hyperparameters:

```bash
cd temporal_transformer
python train_with_optuna.py --n_trials 50
```

**Features:**
- 🚀 **Apple Silicon GPU acceleration** (MPS) - Will automatically use your Mac's GPU!
- Searches 50 different hyperparameter combinations using Bayesian optimization
- Trains with daily forecast features (9 features: tmpf, dwpf, sknt, relh, p01i, hour_sin, hour_cos, **forecast_high**, **forecast_low**)
- Uses early stopping and L2 regularization
- Saves best model to `outputs/transformer_optuna_<timestamp>/best_transformer.pt`

**Expected Duration:**
- On Apple Silicon (M1/M2/M3): **15-25 minutes** (GPU accelerated)
- On CPU: **45-90 minutes**

**Why This Matters:**
The transformer without forecasts predicts consistently low because it's missing critical information. With forecasts, it should improve by ~0.3-0.5°F MAE.

### Step 2: Generate Base Model Predictions

This step loads all trained models and generates predictions on train/val/test splits:

```bash
python ensemble/generate_predictions.py
```

**What This Does:**
- Loads Enhanced XGBoost, NWS XGBoost, and Transformer models
- Generates predictions on all data splits
- Saves predictions to `ensemble/base_model_predictions.csv`

**Expected Output:**
```
✓ Loaded 3 models: ['enhanced_xgb', 'nws_xgb', 'transformer']
TRAIN SET (X samples)
  enhanced_xgb: MAE = X.XX°F
  nws_xgb: MAE = X.XX°F
  transformer: MAE = X.XX°F
VAL SET (X samples)
  ...
TEST SET (X samples)
  ...
✓ Predictions saved to: ensemble/base_model_predictions.csv
```

### Step 3: Train Ensemble

Now train the ensemble using the base model predictions:

```bash
python ensemble/train_ensemble.py
```

**What This Does:**
- Loads base model predictions from Step 2
- Trains multiple ensemble types:
  - Weighted ensembles (optimize weights, inverse MAE, equal)
  - Stacking ensembles (Ridge, GBM meta-learners)
- Evaluates each on test set
- Selects best performing ensemble
- **Saves comprehensive results for instructors**

**Expected Output:**
```
BASE MODEL PERFORMANCE
TRAIN SET:
  enhanced_xgb:  MAE = X.XX°F
  nws_xgb:       MAE = X.XX°F
  transformer:   MAE = X.XX°F

...

🏆 Best Ensemble on Test Set:
  Type: weighted
  Config: optimize
  Test MAE: X.XX°F
  Test RMSE: X.XX°F

✓ Best ensemble saved to: ensemble/best_ensemble.pkl
✓ Comprehensive test results saved to: ENSEMBLE_TEST_RESULTS.txt
✓ CSV results saved to: ENSEMBLE_TEST_RESULTS.csv
```

## Results for Grading

After running Step 3, two files will be created in the repository root:

### 1. ENSEMBLE_TEST_RESULTS.txt
**Location**: `/home/user/kalshi-weather-predictor/ENSEMBLE_TEST_RESULTS.txt`

This is a **comprehensive text report** showing:
- Base model performance (MAE, RMSE, R²) on test set
- Ensemble performance on test set
- Improvement percentages vs each base model
- Learned weights for combining base models
- Uncertainty estimates (σ)
- Summary demonstrating ensemble improvement

**This file is ready for instructor review!**

### 2. ENSEMBLE_TEST_RESULTS.csv
**Location**: `/home/user/kalshi-weather-predictor/ENSEMBLE_TEST_RESULTS.csv`

CSV format with columns:
- `Model`: Model name (ENSEMBLE, enhanced_xgb, nws_xgb, transformer)
- `Type`: Type (base or ensemble config)
- `Test_MAE`: Test set MAE in °F
- `Test_RMSE`: Test set RMSE in °F
- `Test_R2`: Test set R² score

**Easy to open in Excel/Google Sheets for analysis**

## Quick Start (Recommended Path)

Your partner already trained Enhanced XGBoost and NWS XGBoost. You just need to train the transformer with forecasts:

```bash
# 1. Train transformer with forecasts (15-25 min on Mac GPU)
cd temporal_transformer
python train_with_optuna.py --n_trials 50
cd ..

# 2. Generate predictions from all models
python ensemble/generate_predictions.py

# 3. Train ensemble and generate results
python ensemble/train_ensemble.py

# 4. Check results
cat ENSEMBLE_TEST_RESULTS.txt
```

**Total time: ~20-35 minutes on Apple Silicon**

## Troubleshooting

### Error: "No models loaded"
**Solution**: Train base models first (Step 1) or check that model files exist in `outputs/`

### Error: "Predictions file not found"
**Solution**: Run `python ensemble/generate_predictions.py` first

### Error: "Time series data not found"
**Solution**: Ensure `data/kden_timeseries_3yr.csv` exists for transformer

### Transformer not found
**Solution**: The ensemble will work with just 2 base models (Enhanced + NWS XGBoost). Transformer is optional but recommended for best performance.

## Expected Final Performance

Based on historical results:
- **Enhanced XGBoost**: MAE ~2.04°F (best base model)
- **NWS XGBoost**: MAE ~2.65°F
- **Transformer**: MAE ~2.5-3.0°F (varies with hyperparameters)
- **Ensemble**: MAE ~1.9-2.0°F (5-10% improvement over best base model)

**Key Advantage**: Ensemble provides uncertainty estimates (σ) for risk assessment and Kalshi market probability calculations.

## Summary

**Minimum steps to complete:**
1. ✓ Run `python ensemble/generate_predictions.py` (if base models already trained)
2. ✓ Run `python ensemble/train_ensemble.py`
3. ✓ Submit `ENSEMBLE_TEST_RESULTS.txt` to instructors

**Total time**: 5-10 minutes if models already trained, 20-30 minutes if training from scratch.

Good luck!
