# Training Issue: Only 21 Features Used Instead of 49

## Problem Summary

Your models were trained with only **21 features** despite:
- ✓ Training data CSV having all **49 features** (+ TMAX)
- ✓ `timeseries_features.py` generating all **26 advanced intraday features**
- ✓ Data collection script (`collect_enhanced_training_data.py`) working correctly

## Root Cause

The `train_enhanced_model.py` script was **hardcoded** to only use **6 basic temperature features** and was completely ignoring the 26 advanced intraday features.

**Lines 67-74 (OLD VERSION):**
```python
# Base temperature features
feature_cols = [
    'temp_max_so_far',
    'temp_min_morning',
    'temp_mean_morning',
    'temp_std_morning',
    'temp_trend',
    'num_obs_morning',
]
# ❌ MISSING: All 26 advanced intraday features!
```

This meant that even though your training data had columns like:
- `warming_acceleration` (Chinook wind detection)
- `temp_at_11am` (hourly snapshot)
- `temp_mean_last_30min` (recent momentum)
- etc.

The training script **never loaded them** into the feature set!

## What You Had

### Training Data (Correct ✓)
File: `enhanced_model_with_forecasting/data/cutoff_09hr/enhanced_training_data_cutoff_09hr.csv`
- **50 columns total**
- 6 basic temperature features
- 26 advanced intraday features
- Weather variables
- GFS forecasts
- Seasonal features
- Lag features
- TMAX (target)

### Training Script (Broken ✗)
File: `enhanced_model_with_forecasting/train_enhanced_model.py`
- Only loaded 6 basic temperature features
- Total features used: ~21
  - 6 basic temp
  - ~5 weather variables
  - 5 GFS forecasts
  - 7 seasonal
  - 3 lag
- **Missing all 26 advanced features!**

## What Changed (Fixed ✓)

### 1. Added All 26 Advanced Intraday Features

**Lines 76-102 (NEW VERSION):**
```python
# Advanced intraday features (26 features)
advanced_intraday_features = [
    # Timing & peak analysis (3)
    'temp_max_time', 'time_since_max', 'temp_at_cutoff',
    # Recent momentum (4)
    'temp_mean_last_30min', 'temp_mean_last_60min',
    'temp_change_last_30min', 'temp_change_last_60min',
    # Warming rates & acceleration (4)
    'warming_rate_6to9am', 'warming_rate_9to12pm',
    'warming_acceleration', 'max_hourly_warming_rate',
    # Temperature trajectory (3)
    'is_still_rising', 'temp_slope_recent', 'temp_curvature',
    # Morning phase analysis (4)
    'temp_mean_6to9am', 'temp_mean_9to12pm',
    'temp_range_6to9am', 'temp_range_9to12pm',
    # Volatility (3)
    'temp_std_last_60min', 'temp_coefficient_variation', 'num_temp_increases',
    # Hourly snapshots (6)
    'temp_at_6am', 'temp_at_7am', 'temp_at_8am',
    'temp_at_9am', 'temp_at_10am', 'temp_at_11am',
]

# Filter to only include advanced features that exist in the data
available_advanced_features = [f for f in advanced_intraday_features if f in df.columns]

# Combine base + advanced features
feature_cols = feature_cols + available_advanced_features
```

### 2. Added Command-Line Argument for Cutoff Hour

```bash
# Now you can specify which model to train
python train_enhanced_model.py --cutoff_hour 7
python train_enhanced_model.py --cutoff_hour 9
python train_enhanced_model.py --cutoff_hour 12
```

### 3. Updated Output Directory Structure

**OLD:**
```
outputs/20251230_235911/
  └── enhanced_predictions_w_accurate_forecasts_model_20251230_235911.pkl
```

**NEW:**
```
outputs/20251230_235911_09hr/  ← Includes cutoff hour in directory name
  └── enhanced_predictions_w_accurate_forecasts_model_20251230_235911.pkl
```

This makes it easy to organize and find models by cutoff hour.

## Expected Feature Count

After retraining, your models should have **~49 features**:

| Feature Category | Count |
|------------------|-------|
| Basic temperature | 6 |
| **Advanced intraday** | **26** |
| Weather variables | ~5 |
| GFS forecasts | 5 |
| Seasonal | 7 |
| Lag | 3 |
| **TOTAL** | **~49** |

## How to Retrain with All Features

### Step 1: Collect Training Data (if not done)
```bash
cd enhanced_model_with_forecasting
python collect_enhanced_training_data.py --cutoff_hour 9
```

### Step 2: Train Model with ALL Features
```bash
python train_enhanced_model.py --cutoff_hour 9
```

### Step 3: Verify Feature Count
The script will now print:
```
Feature breakdown:
  Basic temperature features: 6
  Advanced intraday features: 26  ← Should see this now!
  Weather variables: 5
  Forecast features: 5
  Seasonal features: 7
  Lag features: 3

Total features: 52  ← Much more than 21!
```

### Step 4: Check Model Output
```bash
ls -lh outputs/*_09hr/
```

You should see:
```
outputs/20251231_010203_09hr/
├── enhanced_predictions_w_accurate_forecasts_model_20251231_010203.pkl
├── enhanced_predictions_w_accurate_forecasts_importance_20251231_010203.csv
└── enhanced_predictions_w_accurate_forecasts_predicts_20251231_010203.csv
```

## Verification Checklist

After retraining, verify:

- [ ] Training output shows **"Advanced intraday features: 26"**
- [ ] Total features is **~49-52** (not 21)
- [ ] Output directory includes cutoff hour: `outputs/{timestamp}_XXhr/`
- [ ] Model file exists: `enhanced_predictions_w_accurate_forecasts_model_{timestamp}.pkl`
- [ ] Feature importance CSV shows advanced features like:
  - `warming_acceleration`
  - `temp_at_11am`
  - `temp_mean_last_30min`
  - etc.

## Complete Workflow (All Cutoff Hours)

```bash
cd enhanced_model_with_forecasting

# 7AM Model
python collect_enhanced_training_data.py --cutoff_hour 7
python train_enhanced_model.py --cutoff_hour 7

# 9AM Model
python collect_enhanced_training_data.py --cutoff_hour 9
python train_enhanced_model.py --cutoff_hour 9

# 12PM Model (Noon)
python collect_enhanced_training_data.py --cutoff_hour 12
python train_enhanced_model.py --cutoff_hour 12
```

Each will create:
- Training data: `data/cutoff_XXhr/enhanced_training_data_cutoff_XXhr.csv`
- Model output: `outputs/{timestamp}_XXhr/`

## Why This Matters

The 26 advanced intraday features are **critical** for Denver weather prediction:

1. **Chinook Wind Detection**
   - `warming_acceleration`: Detects rapid warming
   - `max_hourly_warming_rate`: Catches 30-40°F/hour spikes

2. **Recent Momentum**
   - `temp_mean_last_30min`: Latest trend
   - `temp_change_last_60min`: Recent changes

3. **Morning Patterns**
   - `warming_rate_6to9am`: Early morning behavior
   - `warming_rate_9to12pm`: Late morning behavior
   - `temp_mean_6to9am`, `temp_mean_9to12pm`: Phase analysis

4. **Hourly Snapshots**
   - `temp_at_6am` through `temp_at_11am`: Captures temperature progression

Without these features, the model was essentially blind to Denver's unique rapid temperature changes!

## Next Steps

1. **Delete old models** (only 21 features) from `outputs/` to avoid confusion
2. **Retrain all models** with the fixed script
3. **Update prediction script** to use new models (already done in `predict_with_enhanced_model.py`)
4. **Verify** that predictions now use all 49 features

## Summary

| Issue | Status |
|-------|--------|
| Training data has all features | ✓ Always worked |
| Feature engineering creates all features | ✓ Always worked |
| Training script loads all features | ✗ **FIXED** |
| Models trained with all features | ⏳ **Needs retraining** |
| Prediction script expects all features | ✓ Already updated |

You're now ready to retrain with the full feature set!
