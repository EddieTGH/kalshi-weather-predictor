# NWS Time Series Model Implementation Guide

## Overview

This model predicts KDEN daily high temperatures using NWS time series data, following the Reddit post's advice about handling station types and conversion errors.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Data Collection                             │
│  IEM API → Historical KDEN observations (hourly + 5-minute)  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   Data Cleaning                               │
│  F→C→F Conversion Error Correction                          │
│  - Hourly: Direct conversion (minimal error)                │
│  - 5-minute: Reverse-engineer possible °F values            │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                Feature Engineering                            │
│  From observations up to noon (cutoff_hour=12):             │
│  - temp_max_so_far: Current day's max observed              │
│  - temp_trend: Rate of temperature change (°F/hr)           │
│  - temp_mean_morning: Average morning temp                  │
│  - forecast_high: Professional forecast                     │
│  - tmax_lag_1d, 2d, 3d: Recent highs                        │
│  - Seasonal features: day_of_year_sin/cos                   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                     Model                                     │
│  XGBoost Regression                                          │
│  Predicts: Daily high temperature (TMAX)                    │
└─────────────────────────────────────────────────────────────┘
```

## Key Files

| File | Purpose |
|------|---------|
| `iem_api.py` | Collect historical KDEN time series from IEM |
| `nws_data_cleaner.py` | Handle F→C→F conversion errors |
| `timeseries_features.py` | Extract features from intraday observations |
| `train_nws_model.py` | Training pipeline (to be created) |
| `predict_nws_model.py` | Real-time prediction (to be created) |

## Implementation Steps

### Step 1: Collect Historical Data

```python
from iem_api import IEMDataAPI

# Initialize API client
iem = IEMDataAPI(station_id="KDEN")

# Fetch 3 years of time series data
df_timeseries = iem.fetch_multi_year(years=3)

# Save to CSV
df_timeseries.to_csv('data/kden_timeseries_3yr.csv', index=False)
```

**Output**: 3 years of KDEN observations (~50,000-100,000 rows)

### Step 2: Clean the Data

```python
from iem_api import IEMDataAPI
from nws_data_cleaner import NWSDataCleaner
import pandas as pd

# Load time series data
df = pd.read_csv('data/kden_timeseries_3yr.csv')
df['valid'] = pd.to_datetime(df['valid'])

# Identify observation types (hourly vs 5-minute)
iem = IEMDataAPI()
df = iem.identify_observation_type(df)

# Note: IEM data comes in Fahrenheit (tmpf), but if you have Celsius data:
# Rename tmpf to temp_f_cleaned, or apply cleaning if needed
# For IEM data, tmpf is already in Fahrenheit, so minimal cleaning needed

# If working with NWS API data (in Celsius), apply cleaning:
# df['temp_c'] = ... # your Celsius data
# cleaner = NWSDataCleaner()
# df_cleaned = cleaner.combine_station_types(df, temp_c_col='temp_c')

# For IEM data, just rename the column
df['temp_f_cleaned'] = df['tmpf']

# Save cleaned data
df.to_csv('data/kden_timeseries_cleaned.csv', index=False)
```

### Step 3: Align with Daily Highs

```python
import pandas as pd

# Load cleaned time series
df_ts = pd.read_csv('data/kden_timeseries_cleaned.csv')
df_ts['valid'] = pd.to_datetime(df_ts['valid'])

# Load actual daily highs (from NOAA GHCND data)
df_daily = pd.read_csv('data/raw_weather_data.csv')
df_daily['date'] = pd.to_datetime(df_daily['date'])

# Ensure both have date columns
df_ts['date'] = df_ts['valid'].dt.date
df_daily['date'] = pd.to_datetime(df_daily['date']).dt.date

# Save aligned datasets
df_ts.to_csv('data/kden_timeseries_with_dates.csv', index=False)
```

### Step 4: Create Features

```python
from timeseries_features import TimeSeriesFeatureEngineer
import pandas as pd

# Load data
df_ts = pd.read_csv('data/kden_timeseries_with_dates.csv')
df_ts['valid'] = pd.to_datetime(df_ts['valid'])
df_daily = pd.read_csv('data/raw_weather_data.csv')
df_daily['date'] = pd.to_datetime(df_daily['date']).dt.date

# Initialize feature engineer
fe = TimeSeriesFeatureEngineer(target_column='TMAX')

# Create features using observations up to noon
features_df = fe.create_all_features(
    timeseries_df=df_ts,
    daily_df=df_daily,
    forecast_df=None,  # Add if you have forecasts
    cutoff_hour=12  # Use observations before noon to predict daily high
)

# Merge with actual daily highs (target variable)
features_df['date'] = pd.to_datetime(features_df['date'])
df_daily['date'] = pd.to_datetime(df_daily['date'])
training_data = features_df.merge(
    df_daily[['date', 'TMAX']],
    on='date',
    how='inner'
)

# Save training dataset
training_data.to_csv('data/nws_training_data.csv', index=False)
print(f"Training dataset created: {len(training_data)} days")
```

### Step 5: Train Model

```python
from models.xgboost_model import XGBoostModel
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load training data
df = pd.read_csv('data/nws_training_data.csv')

# Define features and target
feature_cols = [
    'temp_max_so_far', 'temp_min_morning', 'temp_mean_morning',
    'temp_trend', 'num_obs_morning',
    'day_of_year_sin', 'day_of_year_cos',
    'month_sin', 'month_cos',
    'tmax_lag_1d', 'tmax_lag_2d', 'tmax_lag_3d'
]

# If you have forecast data, add:
# feature_cols += ['forecast_high', 'forecast_minus_observed']

X = df[feature_cols].copy()
y = df['TMAX'].copy()

# Remove rows with missing values
valid_mask = ~(X.isna().any(axis=1) | y.isna())
X = X[valid_mask]
y = y[valid_mask]

# Time-based split (don't use random split!)
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Train model
model = XGBoostModel()
model.train(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\nTest Set Performance:")
print(f"  MAE:  {mae:.2f}°F")
print(f"  RMSE: {rmse:.2f}°F")
print(f"  R²:   {r2:.3f}")

# Save model
model.save_model('outputs/nws_timeseries_model.pkl')

# Feature importance
importance_df = model.get_feature_importance(top_n=15)
print("\nTop Features:")
print(importance_df)
```

### Step 6: Real-Time Prediction

```python
from models.xgboost_model import XGBoostModel
from timeseries_features import TimeSeriesFeatureEngineer
from iem_api import IEMDataAPI
import pandas as pd
from datetime import datetime, timedelta

# Load trained model
model = XGBoostModel()
model.load_model('outputs/nws_timeseries_model.pkl')

# Fetch today's observations from NWS or IEM
# Option 1: Use your existing poll_weather_api.py to get real-time NWS data
# Option 2: Fetch from IEM for the last day

iem = IEMDataAPI()
today = datetime.now().date()
yesterday = today - timedelta(days=1)

# Get observations from 6 AM to noon today
df_today = iem.fetch_observations(
    start_date=today.strftime("%Y-%m-%d"),
    end_date=today.strftime("%Y-%m-%d")
)

if df_today is not None and len(df_today) > 0:
    # Clean data
    df_today['temp_f_cleaned'] = df_today['tmpf']

    # Create features
    fe = TimeSeriesFeatureEngineer()

    # Load historical daily highs for lag features
    df_historical = pd.read_csv('data/raw_weather_data.csv')
    df_historical['date'] = pd.to_datetime(df_historical['date']).dt.date

    # Create features
    features = fe.create_all_features(
        timeseries_df=df_today,
        daily_df=df_historical,
        forecast_df=None,
        cutoff_hour=12
    )

    # Make prediction
    feature_cols = [
        'temp_max_so_far', 'temp_min_morning', 'temp_mean_morning',
        'temp_trend', 'num_obs_morning',
        'day_of_year_sin', 'day_of_year_cos',
        'month_sin', 'month_cos',
        'tmax_lag_1d', 'tmax_lag_2d', 'tmax_lag_3d'
    ]

    X_today = features[feature_cols]
    predicted_high = model.predict(X_today)[0]

    print(f"\n{'='*60}")
    print(f"Prediction for {today}")
    print(f"{'='*60}")
    print(f"Temp at noon: {features['temp_max_so_far'].values[0]:.1f}°F")
    print(f"Temp trend: {features['temp_trend'].values[0]:+.1f}°F/hour")
    print(f"Predicted daily high: {predicted_high:.1f}°F")
    print(f"{'='*60}")
```

## Expected Performance

Based on the Reddit post's insights and the model architecture:

| Metric | Expected Value | Reasoning |
|--------|---------------|-----------|
| **MAE** | 1.5-2.5°F | Using observations up to noon provides strong signal for daily high |
| **RMSE** | 2.0-3.5°F | Should beat partner's historical model (4.76°F MAE) |
| **R²** | 0.92-0.96 | High correlation between noon temp and daily high |

**Why this should work well:**
1. **Recency**: Using today's actual observations (not just historical patterns)
2. **Physics**: Temperature typically peaks in afternoon; noon temp + trend is strong predictor
3. **Data quality**: Proper handling of F→C→F errors reduces noise
4. **Simplicity**: Focused features without overfitting

## Model Comparison

Compare against baselines:

1. **Baseline 1**: Today's temp at noon = daily high
2. **Baseline 2**: Yesterday's high + trend
3. **Partner's XGBoost**: Historical patterns only (MAE: 4.76°F)
4. **Your NWS Model**: Time series features (Expected MAE: 1.5-2.5°F)

## Integration with Kalshi Trading

### For Next-Day Trading (Most Valuable)

**Workflow:**
1. At 12:00 PM: Run prediction using morning observations
2. Compare predicted high to Kalshi market prices
3. Look for mispricings (e.g., market says 60-62°F, you predict 64°F)
4. Place trades accordingly

**Confidence Indicators:**
- **High confidence**: Strong temp trend, clear weather, low uncertainty
- **Low confidence**: Kalshi range conflict (1°C spans two ranges), highly variable morning temps

### For Live Trading (Advanced)

Update predictions throughout the day as new observations come in:
- 8 AM prediction (few observations)
- 10 AM prediction (more data)
- 12 PM prediction (best before afternoon peak)
- 2 PM prediction (very confident, high likely hit)

## Next Steps

1. **Collect 3 years of KDEN time series data** (IEM API)
2. **Train initial model** and evaluate performance
3. **Compare against partner's model** and baselines
4. **Add forecast features** (NOAA + OpenMeteo) for additional signal
5. **Backtest on historical Kalshi markets** to estimate expected returns
6. **Deploy real-time prediction pipeline**

## Key Advantages

✅ **Handles NWS data complexity** (F→C→F errors, station types)
✅ **Uses real-time observations** (not just historical patterns)
✅ **Focused on next 6-12 hours** (strongest signal for daily high)
✅ **Simple, interpretable features** (less overfitting)
✅ **Complementary to partner's model** (can ensemble both)

## Code Organization

```
kalshi-weather-predictor/
├── iem_api.py                 # IEM data collection
├── nws_data_cleaner.py        # F→C→F error handling
├── timeseries_features.py     # Feature engineering
├── train_nws_model.py         # Training script (to create)
├── predict_nws_model.py       # Real-time prediction (to create)
├── models/
│   ├── xgboost_model.py       # XGBoost wrapper (existing)
│   └── base_model.py          # Model interface (existing)
└── data/
    ├── kden_timeseries_3yr.csv      # Raw IEM data
    ├── kden_timeseries_cleaned.csv  # After cleaning
    ├── nws_training_data.csv        # Ready for training
    └── raw_weather_data.csv         # Daily highs (existing)
```

## Running the Full Pipeline

```bash
# 1. Collect data (run once, then update periodically)
python -c "from iem_api import IEMDataAPI; iem = IEMDataAPI(); df = iem.fetch_multi_year(years=3); df.to_csv('data/kden_timeseries_3yr.csv', index=False)"

# 2. Create training dataset (run after data collection)
python create_nws_training_data.py  # To be created

# 3. Train model
python train_nws_model.py  # To be created

# 4. Make real-time predictions
python predict_nws_model.py  # To be created
```

## Troubleshooting

**Issue**: Not enough observations before noon
**Solution**: Lower cutoff_hour to 10 or 11, or require minimum number of observations

**Issue**: Kalshi range conflicts (5-minute station data)
**Solution**: Flag these in predictions as lower confidence, or use ensemble with forecasts

**Issue**: Model overfits to recent weather patterns
**Solution**: Use more years of data, add regularization, cross-validate by year

**Issue**: Large errors on unusual weather days
**Solution**: Add precipitation, wind, and pressure features; use forecast as additional signal

## Questions?

Refer to:
- Reddit post for KDEN/NWS data insights
- `nws_data_cleaner.py` for conversion error details
- `timeseries_features.py` for feature definitions
- Your partner's existing code for model training patterns
