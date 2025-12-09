# Enhanced Model Prediction Usage Guide

## Overview

The `predict_with_enhanced_model.py` script predicts daily high temperatures using your trained enhanced model. It automatically fetches all required features from live data sources:

- **Observations**: Time series data from IEM (temperature, wind, dewpoint, etc.)
- **Forecasts**: Multi-model forecasts from OpenMeteo (GFS, ICON, GEM)
- **Lag Features**: Previous 3 days' actual high temperatures
- **Seasonal Features**: Computed from the target date

## Quick Start

### Predict Today's High Temperature

Run at or after 12:00 PM for best results:

```bash
python predict_with_enhanced_model.py
```

### Predict for a Specific Date

```bash
# For a past date
python predict_with_enhanced_model.py --date 2025-11-20

# For a recent date
python predict_with_enhanced_model.py --date 2025-11-27
```

### Include Actual Temperature for Error Tracking

If you know the actual high temperature, include it to calculate prediction error:

```bash
python predict_with_enhanced_model.py --date 2025-11-27 --actual 45.5
```

## Command Line Arguments

| Argument        | Description                         | Default                                | Required |
| --------------- | ----------------------------------- | -------------------------------------- | -------- |
| `--date`        | Date to predict (YYYY-MM-DD)        | Today                                  | No       |
| `--model`       | Path to trained model pickle file   | `outputs/enhanced_with...model....pkl` | No       |
| `--cutoff-hour` | Hour cutoff for observations (0-23) | 12                                     | No       |
| `--actual`      | Actual temperature if known (°F)    | None                                   | No       |
| `--output`      | Output CSV file for predictions log | `predictions_log.csv`                  | No       |

## Examples

### 1. Daily Prediction Workflow

Run this every day at 12:00 PM via cron:

```bash
# Crontab entry (runs at noon every day)
0 12 * * * cd /path/to/kalshi_weather && python predict_with_enhanced_model.py >> logs/predictions.log 2>&1
```

### 2. Backtesting on Historical Dates

Test model accuracy on past dates:

```bash
# November 15, 2025 - actual high was 52°F
python predict_with_enhanced_model.py --date 2025-11-15 --actual 52.0

# November 20, 2025 - actual high was 48°F
python predict_with_enhanced_model.py --date 2025-11-20 --actual 48.0
```

### 3. Using a Different Model

```bash
python predict_with_enhanced_model.py \
  --date 2025-11-27 \
  --model outputs/my_custom_model.pkl
```

### 4. Custom Cutoff Hour

Make predictions using only morning observations (before 10 AM):

```bash
python predict_with_enhanced_model.py --cutoff-hour 10
```

## Output Format

### Console Output

The script prints detailed information:

```
================================================================================
ENHANCED MODEL PREDICTION
================================================================================

Target date: 2025-11-27
Model: outputs/enhanced_with_actual_forecasting_.../model_....pkl
Cutoff hour: 12:00

Loading model from: outputs/.../model.pkl
✓ Model loaded successfully

================================================================================
FETCHING OBSERVATIONS FOR 2025-11-27
================================================================================

✓ Retrieved 145 observations before 12:00
  Time range: 2025-11-27 00:00:00 to 2025-11-27 11:55:00
  Temperature range: 32.5°F to 41.2°F
  Weather variables available: dwpf, sknt, relh, p01i

================================================================================
FETCHING LAG FEATURES (Previous 3 Days)
================================================================================

✓ Retrieved daily highs for 3 days:
  2025-11-24: 45.3°F
  2025-11-25: 48.1°F
  2025-11-26: 43.7°F

================================================================================
FETCHING FORECAST DATA FOR 2025-11-27
================================================================================

✓ Retrieved multi-model forecast for 2025-11-27

Model forecasts:
  gfs_seamless: 46.5°F
  icon_seamless: 47.2°F
  gem_seamless: 45.8°F

  Ensemble mean: 46.5°F (±0.7°F)

================================================================================
CREATING FEATURES
================================================================================

✓ Created 46 features for 2025-11-27
✓ Using 46 features for prediction

================================================================================
MAKING PREDICTION
================================================================================

================================================================================
✓ PREDICTION FOR 2025-11-27
================================================================================

Predicted high temperature: 46.8°F

Key features used:
  temp_max_so_far: 41.20
  forecast_ensemble_high_mean: 46.50
  tmax_lag_1d: 43.70
  day_of_year: 331.00

✓ Prediction saved to: predictions_log.csv

================================================================================
✓ PREDICTION COMPLETE
================================================================================
```

### CSV Output (predictions_log.csv)

Each prediction is appended to the log file:

| timestamp           | target_date | predicted_high | actual_high | error | abs_error |
| ------------------- | ----------- | -------------- | ----------- | ----- | --------- |
| 2025-11-27 12:05:30 | 2025-11-27  | 46.8           | NaN         | NaN   | NaN       |
| 2025-11-28 12:03:15 | 2025-11-28  | 51.2           | 52.0        | -0.8  | 0.8       |

## Feature Collection Details

### 1. Time Series Observations (IEM)

The script fetches observations from Iowa Environmental Mesonet for KDEN (Denver):

- **Source**: https://mesonet.agron.iastate.edu
- **Variables**: Temperature, dewpoint, wind speed, relative humidity, precipitation
- **Frequency**: Hourly + 5-minute observations
- **Cutoff**: Only uses observations before specified hour (default 12:00 PM)

**What it calculates**:

- `temp_max_so_far`: Highest temperature observed up to cutoff
- `temp_min_morning`: Lowest temperature in morning
- `temp_mean_morning`: Average morning temperature
- `temp_std_morning`: Temperature variability
- `temp_trend`: Rate of temperature increase (°F/hour)
- `num_obs_morning`: Number of observations
- Weather stats: `dwpf_mean`, `sknt_max`, `relh_mean`, `p01i_sum`, etc.

### 2. Multi-Model Forecasts (OpenMeteo)

Fetches forecasts from three global weather models:

- **GFS Seamless** (NOAA): US operational model
- **ICON Seamless** (DWD): German weather service model
- **GEM Seamless** (CMC): Canadian meteorological model

**For today's date**: Uses current forecast via `/v1/forecast` endpoint

**For past dates**: Uses historical forecast via `/v1/historical-forecast` endpoint

**Variables per model**:

- High/low temperature
- Precipitation amount and probability
- Wind speed
- Weather code

**Ensemble features**:

- `forecast_ensemble_high_mean`: Average of all model highs
- `forecast_ensemble_high_std`: Spread/uncertainty between models

### 3. Lag Features (IEM)

Fetches the actual high temperatures for the previous 3 days:

- `tmax_lag_1d`: Yesterday's high
- `tmax_lag_2d`: 2 days ago high
- `tmax_lag_3d`: 3 days ago high

### 4. Seasonal Features

Computed directly from the target date:

- `day_of_year`: Day number (1-365)
- `month`: Month number (1-12)
- `day_of_week`: Day of week (0=Monday, 6=Sunday)
- Cyclical encodings: `day_of_year_sin/cos`, `month_sin/cos`

## Error Handling

The script handles common issues gracefully:

### ✗ Future Dates

```
✗ Error: Cannot fetch observations for future date 2025-12-01
  Today is 2025-11-28
```

**Solution**: Only predict for today or past dates.

### ✗ No Observations Available

```
✗ Error: No observations found for 2025-11-27
```

**Solution**: IEM may not have data for that date yet. Wait a few hours/days for data to be archived.

### ✗ Before Cutoff Hour

```
⚠ Warning: Current time is 09:xx, before cutoff hour 12:00
  Prediction will use limited observations from this morning
```

**Solution**: Wait until after 12:00 PM for more observations, or reduce `--cutoff-hour`.

### ✗ Missing Forecast Data

```
✗ Error: Could not fetch forecast data for 2025-11-27
```

**Solution**: OpenMeteo historical forecast API may not have data for very old dates or very recent dates. Try a different date.

### ⚠ Missing Features

```
⚠ Warning: 3 features missing:
  - forecast_gfs_seamless_precip_prob
  - forecast_icon_seamless_weather_code
  - p01i_sum
```

**Impact**: Prediction will still work, but accuracy may be slightly reduced. Missing values are filled with 0.

## Daily Automation

### Option 1: Cron Job (Linux/Mac)

```bash
# Edit crontab
crontab -e

# Add this line to run at 12:05 PM daily
5 12 * * * cd /Users/username/Documents/kalshi_weather && /usr/bin/python3 predict_with_enhanced_model.py >> logs/daily_predictions.log 2>&1
```

### Option 2: Python Scheduler

Create `daily_predictor.py`:

```python
import schedule
import time
import subprocess
from datetime import datetime

def run_prediction():
    print(f"\n{datetime.now()}: Running daily prediction...")
    subprocess.run(["python", "predict_with_enhanced_model.py"])

# Schedule for 12:05 PM every day
schedule.every().day.at("12:05").do(run_prediction)

print("Daily prediction scheduler started. Running at 12:05 PM daily...")
while True:
    schedule.run_pending()
    time.sleep(60)  # Check every minute
```

Run with:

```bash
python daily_predictor.py
```

### Option 3: Systemd Service (Linux)

Create `/etc/systemd/system/weather-prediction.service`:

```ini
[Unit]
Description=Daily Weather Prediction
After=network.target

[Service]
Type=simple
User=your_username
WorkingDirectory=/path/to/kalshi_weather
ExecStart=/usr/bin/python3 predict_with_enhanced_model.py
Restart=no

[Install]
WantedBy=multi-user.target
```

Create timer `/etc/systemd/system/weather-prediction.timer`:

```ini
[Unit]
Description=Run weather prediction daily at noon

[Timer]
OnCalendar=*-*-* 12:05:00
Persistent=true

[Install]
WantedBy=timers.target
```

Enable:

```bash
sudo systemctl enable weather-prediction.timer
sudo systemctl start weather-prediction.timer
```

## Troubleshooting

### "Model not found" Error

```bash
# Check model file exists
ls -lh outputs/enhanced_with_actual_forecasting_20251128_173314/

# Specify full path explicitly
python predict_with_enhanced_model.py --model /full/path/to/model.pkl
```

### Import Errors

```bash
# Make sure you're in the project directory
cd /Users/username/Documents/kalshi_weather

# Check Python path
python -c "import sys; print(sys.path)"
```

### API Rate Limiting

If you see errors about too many requests:

- Wait 1-2 minutes between predictions
- OpenMeteo has rate limits (~10,000 requests/day for free tier)
- IEM is generally more permissive

## Performance Notes

**Typical runtime**: 10-30 seconds per prediction

**Breakdown**:

- Model loading: ~1 second
- Fetch observations: ~3-5 seconds
- Fetch lag features: ~3-5 seconds
- Fetch forecasts: ~5-10 seconds (3 models × ~2 seconds each)
- Feature creation: <1 second
- Prediction: <1 second

**Network dependency**: This script requires internet access to fetch live data from IEM and OpenMeteo APIs.

## Model Performance

Based on test set evaluation:

- **Expected MAE**: ~1.3-1.8°F
- **Baseline (no forecasts)**: ~2.65°F MAE
- **Improvement**: ~35-50% better than baseline

**Best performance when**:

- Run at or after 12:00 PM (more observations)
- All forecast models available
- No missing weather variables
- Recent dates (more reliable data)

## Next Steps

After collecting predictions:

1. **Analyze prediction log**:

   ```python
   import pandas as pd
   df = pd.read_csv('predictions_log.csv')
   print(df[df['actual_high'].notna()]['abs_error'].mean())
   ```

2. **Compare with partner's model**:

   ```bash
   python compare_models.py --model1 enhanced_model.pkl --model2 partner_model.pkl
   ```

3. **Retrain on more recent data** to improve accuracy over time.

## Support

If you encounter issues:

1. Check the error message carefully
2. Verify internet connection
3. Ensure all dependencies are installed
4. Check that the model file exists
5. Try with a different date to isolate the issue
