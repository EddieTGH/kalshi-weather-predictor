# 5-Minute Observation Model with Lag Adjustments

High-precision daily high temperature prediction using 5-minute observations and interpolated hourly forecasts.

## Model Architecture

**Data Sources:**
- **wethr.net**: 5-minute temperature observations (01/20/2025 - 01/04/2026)
- **OpenMeteo**: Hourly forecasts from 4 models (GFS HRRR, NCEP NBM CONUS, GFS Seamless, NWS)

**Key Innovation:**
- **Lag adjustment features** capture "warmer/cooler than expected" signal by comparing actual 5-min observations with interpolated forecasts
- Uses PCHIP interpolation (Piecewise Cubic Hermite Interpolating Polynomial) for smooth temperature curves

**Feature Set (50+ features):**
- Intraday stats: 32 features (temp trends, warming rates, morning phases, etc.)
- Lag adjustments: 6 features (lag_1, lag_3, lag_5, lag_10, lag_20, lag_50)
- Daily forecasts: 6 features (all model highs + ensemble)
- Seasonal: 7 features (day of year, month, cyclical encodings)

**Expected Performance:** MAE 1.0-1.5°F (compared to 1.3-1.8°F for enhanced model)

---

## Quick Start

### 1. Configure Credentials

Edit `config.py` and add your wethr.net API credentials:

```python
WETHR_NET_TOKEN = "your_token_here"
WETHR_NET_COOKIE = "your_cookie_here"
```

### 2. Collect Training Data

Run the modular data collection pipeline:

```bash
python collect_5min_training_data.py --cutoff_hour 12
```

This runs all 5 steps:
1. Fetch wethr.net 5-min observations
2. Extract daily highs + crosscheck with ground truth
3. Fetch OpenMeteo hourly forecasts
4. Interpolate forecasts to 5-min + calculate offsets
5. Calculate intraday stats + lag adjustment features

Outputs saved to `data/` directory.

**Run individual steps** (useful for debugging):
```bash
python collect_5min_training_data.py --step 1  # Run only step 1
python collect_5min_training_data.py --step 3  # Run only step 3
```

### 3. Train Model

Train XGBoost model on the feature set:

```bash
python train_5min_model.py
```

**Outputs:**
- `outputs/model.pkl` - Trained XGBoost model with metadata
- `outputs/feature_importance.csv` - Feature rankings
- `outputs/test_predictions.csv` - Test set results with errors

### 4. Make Predictions

Run predictions using the trained model:

```bash
# Predict for today
python predict_with_5min_model.py

# Predict for specific date
python predict_with_5min_model.py --date 2026-01-05 --cutoff_hour 12

# Validate with actual temp
python predict_with_5min_model.py --actual 45.2
```

---

## Data Files

| File | Rows | Description |
|------|------|-------------|
| `raw_5min_wethrnet.csv` | ~100,000 | All 5-min observations from wethr.net |
| `wethr_net_daily_highs.csv` | ~350 | Daily highs + crosscheck with raw_weather_data.csv |
| `openmeteo_forecasts.csv` | ~8,400 | Hourly forecasts (350 days × 24 hours) |
| `offsets_forecasts_observations_5min.csv` | ~100,000 | 5-min offsets (actual - forecasted) |
| `intraday_stats.csv` | ~350 | Final features (one row per day, 50+ columns) |
| `dropped_dates.log` | Variable | Dates excluded due to missing data |

---

## Configuration

Edit `config.py` to customize model behavior:

### Baseline Model for Lag Calculations

Which forecast model to use for lag adjustments:

```python
BASELINE_MODEL_FOR_LAGS = "ensemble_temp_mean"  # Default (recommended)

# Alternatives:
# BASELINE_MODEL_FOR_LAGS = "gfs_seamless_temp"
# BASELINE_MODEL_FOR_LAGS = "ncep_nbm_conus_temp"
```

### Lag Intervals

Which lag offsets to calculate:

```python
LAG_INTERVALS = [1, 3, 5, 10, 20, 50]  # Default
```

- `lag_1`: Very recent trend (last 1 observation)
- `lag_10`: Recent hour (last 10 observations ≈ 50 min)
- `lag_50`: Full morning trend (last 50 observations ≈ 4 hours)

### Data Quality Threshold

Minimum observations per day to consider complete:

```python
MIN_OBSERVATIONS_PER_DAY = 280  # Default
# 280 observations ≈ one every 5 min from midnight to midnight
```

---

## How Lag Adjustments Work

**Key Innovation:** Lag features capture how much warmer/cooler the day is running compared to the forecast.

**Formula:**
```
lag_N = avg(last N offsets before cutoff) + daily_high_forecast

where:
  offset = actual_temp - forecasted_temp
  daily_high_forecast = max(ensemble_temp_mean for the day)
```

**Example** (lag_10 at 12:00 noon):
1. Get last 10 offsets: `[+1.8, +1.8, +1.8, ..., +1.8]°F`
2. Average: `avg_offset = 1.8°F`
3. Daily high forecast: `max(ensemble_temp_mean) = 52.0°F`
4. Result: `lag_10 = 1.8 + 52.0 = 53.8°F`

**Interpretation:** Temps have been 1.8°F warmer than forecast all morning, so we adjust the forecasted high upward by 1.8°F.

---

## Feature Breakdown

### Intraday Stats (32 features)

From `TimeSeriesFeatureEngineer.calculate_intraday_stats()`:

**Basic Stats:**
- `temp_max_so_far`, `temp_min_morning`, `temp_mean_morning`, `temp_std_morning`, `temp_trend`, `num_obs_morning`

**Timing & Peak Analysis:**
- `temp_max_time`, `time_since_max`, `temp_at_cutoff`

**Recent Momentum:**
- `temp_mean_last_30min`, `temp_mean_last_60min`, `temp_change_last_30min`, `temp_change_last_60min`

**Warming Rates & Acceleration:**
- `warming_rate_6to9am`, `warming_rate_9to12pm`, `warming_acceleration`, `max_hourly_warming_rate`

**Temperature Trajectory:**
- `is_still_rising`, `temp_slope_recent`, `temp_curvature`

**Morning Phase Analysis:**
- `temp_mean_6to9am`, `temp_mean_9to12pm`, `temp_range_6to9am`, `temp_range_9to12pm`

**Volatility:**
- `temp_std_last_60min`, `temp_coefficient_variation`, `num_temp_increases`

**Hourly Snapshots:**
- `temp_at_6am`, `temp_at_7am`, `temp_at_8am`, `temp_at_9am`, `temp_at_10am`, `temp_at_11am`

### Lag Adjustment Features (6 features)

- `lag_1`, `lag_3`, `lag_5`, `lag_10`, `lag_20`, `lag_50`

### Daily Forecast Features (6 features)

- `forecast_gfs_hrrr_high`
- `forecast_ncep_nbm_conus_high`
- `forecast_gfs_seamless_high`
- `forecast_nws_high`
- `forecast_ensemble_high_mean`
- `forecast_ensemble_high_std`

### Seasonal Features (7 features)

- `day_of_year`, `month`, `day_of_week`
- `day_of_year_sin`, `day_of_year_cos` (cyclical encoding)
- `month_sin`, `month_cos` (cyclical encoding)

---

## Model Performance

**Training Metrics** (typical):
- Train MAE: 0.8-1.2°F
- Train RMSE: 1.2-1.6°F

**Test Metrics** (expected):
- Test MAE: 1.0-1.5°F
- Test RMSE: 1.5-2.0°F

**Comparison to Enhanced Model:**
| Model | MAE | RMSE | Observations | Forecasts |
|-------|-----|------|--------------|-----------|
| Enhanced Model | 1.3-1.8°F | ~2.0°F | Hourly | Daily |
| **5-Min Model** | **1.0-1.5°F** | **~1.8°F** | **5-minute** | **Interpolated hourly** |

**Improvement:** ~0.3°F lower MAE due to higher resolution observations and lag adjustments.

---

## Troubleshooting

### Problem: "No wethr.net data for date X"

**Causes:**
- Invalid API credentials in `config.py`
- Wethr.net server is down or rate-limiting
- Date is outside available range (01/20/2025 - 01/04/2026)

**Solutions:**
1. Check credentials in `config.py`
2. Verify wethr.net is accessible in browser
3. Check date range

### Problem: "High mismatch between wethr.net high and raw_weather_data.csv"

**Causes:**
- Sensor issues on specific days
- Different measurement standards
- Timing differences (wethr.net uses local time, raw_weather_data may use UTC)

**Expected Behavior:**
- Small mismatch rate (< 5%) is normal
- Model uses `raw_weather_data.csv` TMAX as ground truth
- Flagged mismatches are logged but don't affect training

### Problem: "Model MAE > 2.0°F"

**Causes:**
- Poor data quality (many incomplete days)
- Lag features not being used by model
- Interpolation issues

**Solutions:**
1. Check `data/dropped_dates.log` - high drop rate indicates data issues
2. Review `outputs/feature_importance.csv` - lag features should be in top 20
3. Try different baseline model in `config.py` (e.g., `gfs_seamless_temp`)
4. Visualize interpolation for a sample day:
   ```python
   import pandas as pd
   import matplotlib.pyplot as plt

   df = pd.read_csv('data/offsets_forecasts_observations_5min.csv')
   day_data = df[df['date'] == '2025-12-25']
   plt.plot(day_data['time'], day_data['actual_temp'], label='Actual')
   plt.plot(day_data['time'], day_data['forecasted_temp'], label='Forecast')
   plt.legend()
   plt.show()
   ```

### Problem: ":53 minute observations causing issues"

**Not a Problem!**
- :53 minute observations are **valid data** from wethr.net
- They are hourly observations sampled at :53 instead of :00
- PCHIP interpolation handles irregular time spacing automatically
- **Do not filter them out**

### Problem: "Insufficient forecast data for date X"

**Causes:**
- OpenMeteo API returned incomplete data
- Baseline model column missing
- Date outside OpenMeteo coverage

**Solutions:**
1. Re-run Step 3 to fetch forecasts again
2. Check OpenMeteo API status
3. Try different date range

---

## Technical Details

### PCHIP Interpolation

**Why PCHIP?**
- Produces smooth curves without overshoot
- Preserves monotonicity (no artificial peaks/valleys)
- Better than linear interpolation for temperature data

**Usage:**
```python
from scipy.interpolate import PchipInterpolator

hourly_times = [6, 7, 8, 9, 10, 11, 12]
hourly_temps = [35.2, 37.1, 39.5, 42.3, 45.1, 47.8, 50.2]

pchip = PchipInterpolator(hourly_times, hourly_temps)

five_min_times = [6.00, 6.083, 6.166, ...]  # Every 5 min
five_min_temps = pchip(five_min_times)
```

### Ground Truth Selection

**Why use `raw_weather_data.csv` TMAX instead of wethr.net?**
- `raw_weather_data.csv` is the official historical record
- Consistent across all training data
- Wethr.net may have sensor drift or recalibration
- Crosscheck with wethr.net flags potential issues but doesn't override

### Missing Data Handling

**Strategy:** Drop days with missing data, log for review

**Dropped if:**
- < 280 observations in a day (incomplete coverage)
- Missing confirmed_high (no ground truth)
- Missing forecast data (can't calculate features)
- Missing any critical feature (e.g., temp_max_so_far)

**Rationale:** Better to train on clean data than impute missing values that may introduce bias.

---

## File Structure

```
accurate_5min_observations_model/
├── README.md                          # This file
├── config.py                          # Configuration (credentials, params)
├── wethr_net_api.py                   # Wethr.net API client
├── collect_5min_training_data.py      # Modular data collection (5 steps)
├── train_5min_model.py                # XGBoost training script
├── predict_with_5min_model.py         # Real-time prediction script
├── data/                              # Intermediate data
│   ├── raw_5min_wethrnet.csv
│   ├── wethr_net_daily_highs.csv
│   ├── openmeteo_forecasts.csv
│   ├── offsets_forecasts_observations_5min.csv
│   ├── intraday_stats.csv
│   └── dropped_dates.log
└── outputs/                           # Model outputs
    ├── model.pkl
    ├── feature_importance.csv
    └── test_predictions.csv
```

---

## Future Improvements

**Potential enhancements:**
1. **Adaptive lag intervals** - Optimize lag values based on time of year
2. **Ensemble of models** - Combine predictions from multiple cutoff hours
3. **Forecast uncertainty** - Use ensemble_temp_std to weight predictions
4. **Chinook wind detection** - Special handling for rapid warming events
5. **Real-time updates** - Continuously update predictions as new observations arrive

---

## References

**Data Sources:**
- **wethr.net**: 5-minute ASOS observations (https://wethr.net)
- **OpenMeteo**: Historical forecast API (https://open-meteo.com)
- **NOAA**: Official daily highs (Climate Data Online)

**Methods:**
- **PCHIP Interpolation**: Fritsch & Carlson (1980). "Monotone Piecewise Cubic Interpolation"
- **XGBoost**: Chen & Guestrin (2016). "XGBoost: A Scalable Tree Boosting System"
- **Feature Engineering**: Custom intraday statistics based on meteorological principles

---

## Support

**Issues:**
- Check `data/dropped_dates.log` for data quality issues
- Review `outputs/feature_importance.csv` to understand model behavior
- Visualize predictions in `outputs/test_predictions.csv`

**Questions:**
- Review this README
- Check existing `enhanced_model_with_forecasting/` for similar patterns
- Examine `models/shared/timeseries_features.py` for feature definitions

---

## License

This model is part of the Kalshi Weather Predictor project.
