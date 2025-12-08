# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A modular ML pipeline for predicting daily high temperatures (TMAX) using historical weather data and real-time forecast integration. The system combines machine learning models (XGBoost with baseline comparisons) with NOAA API integration for both historical data collection and live weather observation polling.

## Essential Commands

### Data Collection
```bash
# Initial data collection (30 years of historical data)
python collect_data.py --years 30

# Update existing data with recent observations
python collect_data.py --update
```

### Model Training
```bash
# Train XGBoost model with default settings
python train.py --data data/raw_weather_data.csv --model xgboost

# Full training with custom parameters
python train.py \
    --data data/raw_weather_data.csv \
    --model xgboost \
    --target TMAX \
    --train-end-year 2018 \
    --val-end-year 2019 \
    --output-dir results
```

### Model Comparison
```bash
# Compare XGBoost against baselines (historical avg, 7-day moving avg)
python compare_models.py --model results/20251123_191715/XGBoost.pkl
```

### Making Predictions
```bash
# Predict specific date
python predict.py --model results/20251123_191715/XGBoost.pkl --date 2025-11-24

# Predict next 7 days
python predict.py --model results/20251123_191715/XGBoost.pkl --n-days 7

# Skip auto-update of data
python predict.py --model results/20251123_191715/XGBoost.pkl --date 2025-11-24 --no-update
```

### Live Observation Polling
```bash
# Poll NOAA observations and compare against forecasts
python poll_weather_api.py
```

## Architecture

### Core Data Flow

1. **Historical Data Pipeline**: `api.py` → `collect_data.py` → `data/raw_weather_data.csv`
2. **Training Pipeline**: Raw data → `feature_engineering.py` → `train.py` → Trained model
3. **Prediction Pipeline**: Trained model + new data → `predict.py` → Temperature predictions
4. **Live Observation System**: `forecast_fetcher.py` + `poll_weather_api.py` → Real-time monitoring

### Module Architecture

#### Data Acquisition Layer
- **`api.py`**: `WeatherDataAPI` class handles NOAA NCDC API communication
  - Fetches: TMAX, TMIN, PRCP, AWND from GHCND:USW00003017 (Denver Intl Airport)
  - Handles pagination, date chunking, rate limiting
  - Default station: Denver International Airport

- **`collect_data.py`**: `DataCollector` transforms API responses to CSV
  - Supports incremental updates via `--update` flag
  - Pivots from long-format API data to wide-format daily records

- **`forecast_fetcher.py`**: `ForecastManager` handles NOAA weather.gov forecast API
  - Fetches hourly forecasts for next 24+ hours
  - Time-aware forecast selection (uses previous hour's forecast for 0-30 min past, next hour's forecast for 35-60 min past)
  - Auto-refresh every 2 hours

- **`poll_weather_api.py`**: Real-time observation polling system
  - Polls NOAA observations every 5 minutes + hourly at :53
  - Compares observations against forecasts
  - Logs with delay tracking and forecast accuracy metrics

#### Feature Engineering Layer
- **`feature_engineering.py`**: `FeatureEngineer` class creates ML features
  - **Null Handling**: Drops TAVG/SNOW (>30% null), imputes AWND (mean), TMIN (forward fill), PRCP (0)
  - **Temporal Features**: day_of_year, month, week_of_year, cyclical encodings (sin/cos)
  - **Historical Features**: Mean/std/min/max for same day in previous years
  - **Lagged Features**: Weather from 1-3 days ago
  - **Rolling Features**: 7/14/30-day moving averages and standard deviations
  - **Trend Features**: Temperature changes, recent extremes
  - Modular design: each feature type has its own method in `create_features()`

#### Model Layer
- **`models/base_model.py`**: `BaseModel` abstract class defines interface
  - All models must implement: `train()`, `predict()`, `evaluate()`
  - Provides: model save/load, metrics calculation, feature importance interface

- **`models/xgboost_model.py`**: `XGBoostModel` implementation
  - Hyperparameter tuning via TimeSeriesSplit cross-validation
  - Feature importance extraction
  - Configurable via constructor kwargs

- **Baseline Models** (in `train.py`):
  - `BaselineModel1`: Historical average for same month-day
  - `BaselineModel2`: 7-day moving average

#### Training & Prediction Layer
- **`train.py`**: `WeatherPredictionPipeline` orchestrates full training
  - **Critical**: Uses chronological split (NOT random) to prevent data leakage
  - Default splits: Train (up to 2018), Validation (2019), Test (2020+)
  - TimeSeriesSplit for hyperparameter CV within training set
  - Saves: model, engineered features, CV results, metrics, feature importance, hyperparameters

- **`predict.py`**: `WeatherPredictor` for inference
  - Auto-updates historical data before predictions (disable with `--no-update`)
  - Integrates `weather_forecasts.py` for expert forecast aggregation
  - Handles feature engineering for new dates using historical context

- **`compare_models.py`**: Standalone comparison against baselines
  - Loads pre-trained XGBoost model
  - Compares MAE, RMSE, R², MAPE against Baseline1 and Baseline2

#### Forecast Integration Layer
- **`weather_forecasts.py`**: `WeatherForecastAggregator` framework
  - Abstract `WeatherForecastSource` base class for pluggable forecast sources
  - `NOAAWeatherGovSource`: Implements NOAA weather.gov API
  - Designed for multi-source aggregation (can add Weather Underground, Dark Sky, etc.)

### Key Design Patterns

1. **Modular Feature Engineering**: Add new features by creating a method in `FeatureEngineer` and calling it in `create_features()`

2. **Model Swapping**: Create new model classes inheriting from `BaseModel`, implement required methods, import in `train.py`

3. **Chronological Data Splitting**: ALWAYS use time-based splits for training/validation/test to avoid leaking future information

4. **Dual Data Sources**: System combines historical NCDC data (for training) with real-time weather.gov observations (for monitoring)

5. **Forecast-Observation Comparison**: `poll_weather_api.py` logs actual vs. forecasted temperatures with delta tracking for accuracy analysis

## Important File Paths

- **Environment Config**: `.env` (contains NCDC_TOKEN and BASE_URL, excluded from git)
- **Historical Data**: `data/raw_weather_data.csv`
- **Model Outputs**: `results/YYYYMMDD_HHMMSS/` (contains model, metrics, feature importance, predictions)
- **Observation Logs**: `observation_times.txt` (real-time polling output)

## Environment Setup

Required in `.env`:
```
NCDC_TOKEN=your_noaa_token_here
BASE_URL=https://www.ncdc.noaa.gov/cdo-web/api/v2/data
```

Station configuration (default Denver International):
- Station ID: `GHCND:USW00003017`
- Lat/Lon: `39.8561, -104.6737`

## Data Types Collected

Current: TMAX, TMIN, PRCP, AWND (TAVG and SNOW dropped due to >30% nulls)

Recommended additions (see comments in `api.py`):
- Atmospheric pressure
- Dewpoint temperature
- Cloud cover percentage
- Wind direction
- Relative humidity

## Testing & Development

Time-based split ensures no data leakage:
- Training set: Data up to 2018
- Validation set: 2019 (for hyperparameter tuning)
- Test set: 2020+ (final evaluation)

Expected performance metrics:
- MAE: 3-5°F
- RMSE: 4-6°F
- R²: 0.85-0.92

## Extension Points

1. **Add New Model**: Inherit from `BaseModel`, implement `train()`, `predict()`, `evaluate()`
2. **Add Features**: Create method in `FeatureEngineer.create_features()`
3. **Add Data Types**: Modify `datatypes` list in `api.py`, re-run `collect_data.py`
4. **Add Forecast Source**: Inherit from `WeatherForecastSource` in `weather_forecasts.py`
5. **Change Station**: Update `station_id` in `api.py` and lat/lon in `forecast_fetcher.py`
