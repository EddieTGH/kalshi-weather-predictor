"""
Real-Time Prediction with 5-Minute Observation Model

Makes predictions using the trained model and current observations/forecasts.

Usage:
    # Predict for today
    python predict_with_5min_model.py

    # Predict for specific date
    python predict_with_5min_model.py --date 2026-01-05

    # Specify cutoff hour
    python predict_with_5min_model.py --cutoff_hour 12

    # Validate with actual temperature
    python predict_with_5min_model.py --actual 45.2
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
import argparse
from datetime import datetime, timedelta
from scipy.interpolate import PchipInterpolator

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import config
from wethr_net_api import WethrNetAPI
from models.shared.timeseries_features import TimeSeriesFeatureEngineer
from forecast_collector import ForecastCollector


def load_model(model_path):
    """
    Load trained model from pickle file

    Args:
        model_path: Path to model.pkl

    Returns:
        Tuple of (model, feature_names, model_metadata)
    """
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)

    # Handle both dict and direct model formats
    if isinstance(model_data, dict):
        return model_data['model'], model_data['feature_names'], model_data
    else:
        return model_data, None, {}


def fetch_observations(target_date, cutoff_hour):
    """
    Fetch 5-minute observations from wethr.net for target date

    Args:
        target_date: Date object
        cutoff_hour: Only fetch observations before this hour

    Returns:
        DataFrame with observations up to cutoff_hour
    """
    print(f"\n[1/5] Fetching wethr.net observations for {target_date}...")

    api = WethrNetAPI(
        csrf_token=config.WETHR_NET_TOKEN,
        cookie=config.WETHR_NET_COOKIE,
        base_url=config.WETHR_NET_BASE_URL,
        station_code=config.STATION_ID
    )

    # Fetch observations
    df = api.fetch_5min_observations(
        start_date=target_date.strftime('%Y-%m-%d'),
        end_date=target_date.strftime('%Y-%m-%d')
    )

    if df is None or df.empty:
        print(f"  ✗ No observations found for {target_date}")
        return None

    # Filter to before cutoff
    df['hour'] = df['datetime'].dt.hour
    df = df[df['hour'] < cutoff_hour]

    if df.empty:
        print(f"  ✗ No observations before {cutoff_hour}:00")
        return None

    print(f"  ✓ Retrieved {len(df)} observations before {cutoff_hour}:00")
    return df


def fetch_forecasts(target_date):
    """
    Fetch OpenMeteo hourly forecasts for target date

    Args:
        target_date: Date object

    Returns:
        DataFrame with hourly forecasts
    """
    print(f"\n[2/5] Fetching OpenMeteo forecasts for {target_date}...")

    collector = ForecastCollector(lat=config.LATITUDE, lon=config.LONGITUDE)

    df = collector.fetch_all_forecasts(
        start_date=target_date.strftime('%Y-%m-%d'),
        end_date=target_date.strftime('%Y-%m-%d')
    )

    if df is None or df.empty:
        print(f"  ✗ No forecasts found for {target_date}")
        return None

    print(f"  ✓ Retrieved {len(df)} hourly forecasts")
    return df


def interpolate_and_calculate_offsets(df_obs, df_forecasts, cutoff_hour):
    """
    Interpolate forecasts to 5-minute intervals and calculate offsets

    Args:
        df_obs: DataFrame with observations
        df_forecasts: DataFrame with hourly forecasts
        cutoff_hour: Hour cutoff

    Returns:
        DataFrame with offsets
    """
    print(f"\n[3/5] Interpolating forecasts and calculating offsets...")

    # Prepare observations
    df_obs['date'] = df_obs['datetime'].dt.date
    df_obs['hour'] = df_obs['datetime'].dt.hour
    df_obs['minute'] = df_obs['datetime'].dt.minute
    df_obs['fractional_time'] = df_obs['hour'] + df_obs['minute'] / 60.0

    # Prepare forecasts
    df_forecasts['datetime'] = pd.to_datetime(df_forecasts['datetime'])
    df_forecasts['date'] = df_forecasts['datetime'].dt.date
    df_forecasts['hour'] = df_forecasts['datetime'].dt.hour

    baseline_col = config.BASELINE_MODEL_FOR_LAGS

    # Get target date
    target_date = df_obs['date'].iloc[0]

    # Get hourly forecasts for this day
    day_forecasts = df_forecasts[df_forecasts['date'] == target_date].sort_values('hour')

    if day_forecasts.empty or baseline_col not in day_forecasts.columns:
        print(f"  ✗ No forecast data available for baseline model: {baseline_col}")
        return None

    # Extract hourly temps
    hourly_times = day_forecasts['hour'].values
    hourly_temps = day_forecasts[baseline_col].values

    # Remove NaN values
    valid_mask = ~np.isnan(hourly_temps)
    if valid_mask.sum() < 2:
        print(f"  ✗ Insufficient valid forecast data")
        return None

    hourly_times = hourly_times[valid_mask]
    hourly_temps = hourly_temps[valid_mask]

    # Create PCHIP interpolator
    pchip = PchipInterpolator(hourly_times, hourly_temps)

    # Interpolate to each observation time
    interpolated_rows = []
    for _, obs_row in df_obs.iterrows():
        obs_time = obs_row['fractional_time']

        # Only interpolate within observed hourly range
        if obs_time < hourly_times.min() or obs_time > hourly_times.max():
            continue

        forecasted_temp = float(pchip(obs_time))

        interpolated_rows.append({
            'date': target_date,
            'time': obs_time,
            'actual_temp': obs_row['temperature_f'],
            'forecasted_temp': forecasted_temp,
            'offset': obs_row['temperature_f'] - forecasted_temp
        })

    df_offsets = pd.DataFrame(interpolated_rows)

    if df_offsets.empty:
        print(f"  ✗ No interpolated data generated")
        return None

    print(f"  ✓ Calculated {len(df_offsets)} 5-min offsets")
    print(f"  Avg offset: {df_offsets['offset'].mean():.2f}°F")

    return df_offsets


def calculate_features(df_offsets, df_forecasts, target_date, cutoff_hour):
    """
    Calculate all features needed for prediction

    Args:
        df_offsets: DataFrame with offsets
        df_forecasts: DataFrame with hourly forecasts
        target_date: Date object
        cutoff_hour: Hour cutoff

    Returns:
        DataFrame with features (single row)
    """
    print(f"\n[4/5] Calculating features...")

    # ================================================================
    # A. Prepare for TimeSeriesFeatureEngineer
    # ================================================================
    df_obs = df_offsets.copy()
    df_obs['date'] = pd.to_datetime(df_obs['date'])
    df_obs['hour'] = (df_obs['time'] // 1).astype(int)
    df_obs['minute'] = ((df_obs['time'] % 1) * 60).astype(int)
    df_obs['valid'] = pd.to_datetime(
        df_obs['date'].astype(str) + ' ' +
        df_obs['hour'].astype(str).str.zfill(2) + ':' +
        df_obs['minute'].astype(str).str.zfill(2)
    )
    df_obs['temp_f_cleaned'] = df_obs['actual_temp']

    # ================================================================
    # B. Calculate intraday stats
    # ================================================================
    fe = TimeSeriesFeatureEngineer(target_column='confirmed_high')

    intraday_stats = fe.calculate_intraday_stats(
        df_obs,
        date_col='date',
        temp_col='temp_f_cleaned',
        cutoff_hour=cutoff_hour
    )

    print(f"  ✓ Calculated intraday stats ({len(intraday_stats.columns)} features)")

    # ================================================================
    # C. Calculate lag adjustment features
    # ================================================================
    baseline_col = config.BASELINE_MODEL_FOR_LAGS

    # Calculate daily high forecast
    df_forecasts['datetime'] = pd.to_datetime(df_forecasts['datetime'])
    df_forecasts['date'] = pd.to_datetime(df_forecasts['datetime'].dt.date)

    daily_high_forecast = df_forecasts[df_forecasts['date'] == pd.to_datetime(target_date)][baseline_col].max()

    if np.isnan(daily_high_forecast):
        print(f"  ⚠ Warning: No daily high forecast available")
        daily_high_forecast = df_offsets['forecasted_temp'].max()  # Fallback

    # Calculate each lag feature
    for lag_n in config.LAG_INTERVALS:
        if len(df_offsets) >= lag_n:
            last_n_offsets = df_offsets['offset'].tail(lag_n)
            avg_offset = last_n_offsets.mean()
            intraday_stats[f'lag_{lag_n}'] = avg_offset + daily_high_forecast
        else:
            # Not enough observations - use best guess
            avg_offset = df_offsets['offset'].mean()
            intraday_stats[f'lag_{lag_n}'] = avg_offset + daily_high_forecast

    print(f"  ✓ Calculated lag features ({len(config.LAG_INTERVALS)} features)")

    # ================================================================
    # D. Add daily high forecasts from all models
    # ================================================================
    target_forecasts = df_forecasts[df_forecasts['date'] == pd.to_datetime(target_date)]

    # Safely add forecast features, using NaN if column doesn't exist
    forecast_features = {
        'forecast_gfs_hrrr_high': 'gfs_hrrr_temp',
        'forecast_ncep_nbm_conus_high': 'ncep_nbm_conus_temp',
        'forecast_gfs_seamless_high': 'gfs_seamless_temp',
        'forecast_ensemble_high_mean': 'ensemble_temp_mean',
        'forecast_ensemble_high_std': 'ensemble_temp_std'
    }

    for feature_name, col_name in forecast_features.items():
        if col_name in target_forecasts.columns:
            if col_name == 'ensemble_temp_std':
                intraday_stats[feature_name] = target_forecasts[col_name].mean()
            else:
                intraday_stats[feature_name] = target_forecasts[col_name].max()
        else:
            print(f"  ⚠ Warning: Column '{col_name}' not found, using NaN")
            intraday_stats[feature_name] = np.nan

    print(f"  ✓ Added daily forecast features (5 features)")

    # ================================================================
    # E. Add seasonal features
    # ================================================================
    intraday_stats = fe.create_temporal_features(intraday_stats, date_col='date')

    print(f"  ✓ Added seasonal features")

    return intraday_stats


def predict(target_date=None, cutoff_hour=None, actual_high=None):
    """
    Make prediction for target date using trained model

    Args:
        target_date: Date to predict (defaults to today)
        cutoff_hour: Hour cutoff (defaults to config default)
        actual_high: Actual high temp for validation (optional)

    Returns:
        Predicted high temperature in °F
    """
    print("=" * 80)
    print("5-MINUTE OBSERVATION MODEL PREDICTION")
    print("=" * 80)

    # Set defaults
    if target_date is None:
        target_date = datetime.now().date()

    if cutoff_hour is None:
        cutoff_hour = config.DEFAULT_CUTOFF_HOUR

    print(f"\nTarget Date: {target_date}")
    print(f"Cutoff Hour: {cutoff_hour}:00 MST")

    # Load model
    model_path = os.path.join(config.MODEL_OUTPUT_DIR, 'model.pkl')
    if not os.path.exists(model_path):
        print(f"\n✗ Error: Model not found at {model_path}")
        print("  Run train_5min_model.py first")
        return None

    model, feature_names, metadata = load_model(model_path)
    print(f"\n✓ Model loaded: {metadata.get('model_name', 'Unknown')}")
    if 'test_mae' in metadata:
        print(f"  Model Test MAE: {metadata['test_mae']:.3f}°F")

    # Fetch observations
    df_obs = fetch_observations(target_date, cutoff_hour)
    if df_obs is None:
        return None

    # Fetch forecasts
    df_forecasts = fetch_forecasts(target_date)
    if df_forecasts is None:
        return None

    # Interpolate and calculate offsets
    df_offsets = interpolate_and_calculate_offsets(df_obs, df_forecasts, cutoff_hour)
    if df_offsets is None:
        return None

    # Calculate features
    features = calculate_features(df_offsets, df_forecasts, target_date, cutoff_hour)

    # Make prediction
    print(f"\n[5/5] Making prediction...")

    # Ensure all required features are present
    missing_features = set(feature_names) - set(features.columns)
    if missing_features:
        print(f"  ⚠ Warning: Missing features: {missing_features}")
        print(f"  Filling with 0...")
        for feat in missing_features:
            features[feat] = 0

    # Reorder features to match training
    X = features[feature_names].values

    predicted_high = model.predict(X)[0]

    # Print result
    print("\n" + "=" * 80)
    print("PREDICTION RESULT")
    print("=" * 80)
    print(f"\nPredicted High: {predicted_high:.1f}°F")

    if actual_high is not None:
        error = predicted_high - actual_high
        print(f"Actual High:    {actual_high:.1f}°F")
        print(f"Error:          {error:+.1f}°F")
        print(f"Abs Error:      {abs(error):.1f}°F")

    # Show contributing factors
    print(f"\nKey Contributing Factors:")
    print(f"  Temp max so far:        {features['temp_max_so_far'].iloc[0]:.1f}°F")
    print(f"  Temp at cutoff:         {features['temp_at_cutoff'].iloc[0]:.1f}°F")
    print(f"  Ensemble forecast high: {features['forecast_ensemble_high_mean'].iloc[0]:.1f}°F")
    print(f"  Lag 10 adjusted:        {features['lag_10'].iloc[0]:.1f}°F")
    print(f"  Warming rate 9-12:      {features['warming_rate_9to12pm'].iloc[0]:.2f}°F/hr")

    return predicted_high


def main():
    parser = argparse.ArgumentParser(
        description="Make real-time prediction with 5-minute observation model"
    )
    parser.add_argument(
        '--date',
        type=str,
        help='Target date in YYYY-MM-DD format (default: today)'
    )
    parser.add_argument(
        '--cutoff_hour',
        type=int,
        default=config.DEFAULT_CUTOFF_HOUR,
        help=f'Hour cutoff (default: {config.DEFAULT_CUTOFF_HOUR})'
    )
    parser.add_argument(
        '--actual',
        type=float,
        help='Actual high temperature for validation'
    )

    args = parser.parse_args()

    # Parse date
    if args.date:
        target_date = datetime.strptime(args.date, '%Y-%m-%d').date()
    else:
        target_date = None

    # Make prediction
    predict(
        target_date=target_date,
        cutoff_hour=args.cutoff_hour,
        actual_high=args.actual
    )


if __name__ == "__main__":
    main()
