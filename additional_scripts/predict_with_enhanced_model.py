"""
Predict Daily High Temperature Using Enhanced Model

This script uses the trained enhanced model to predict the daily high temperature
for a specified date. It fetches all required features:
- Time series observations from IEM (up to 12pm)
- Multi-model forecasts from OpenMeteo
- Lag features from previous days' actual TMAX
- Seasonal features computed from date

Usage:
    # Predict for a specific date
    python predict_with_enhanced_model.py --date 2025-11-27

    # Predict for today
    python predict_with_enhanced_model.py

    # Use specific model
    python predict_with_enhanced_model.py --date 2025-11-27 --model outputs/my_model.pkl

Output:
    - Console: Prediction and feature summary
    - CSV: predictions_log.csv with timestamp, actual, error tracking
"""
import pandas as pd
import numpy as np
import pickle
import argparse
import os
import sys
from datetime import datetime, timedelta, date as date_type
from typing import Optional, Tuple

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.shared.iem_api import IEMDataAPI
from models.shared.timeseries_features import TimeSeriesFeatureEngineer
from enhanced_model_with_forecasting.enhanced_forecast_collector import DailyForecastCollector


def load_model(model_path: str):
    """Load trained model from pickle file."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Loading model from: {model_path}")
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)

    # Handle both direct model objects and dictionary wrappers
    if isinstance(model_data, dict):
        if 'model' in model_data:
            model = model_data['model']
            feature_names = model_data.get('feature_names', None)
            print("✓ Model loaded successfully")
            print(f"  Model type: {model_data.get('model_name', 'Unknown')}")
            if feature_names:
                print(f"  Features: {len(feature_names)}")
            return model, feature_names
        else:
            raise ValueError("Pickle file is a dict but doesn't contain 'model' key")
    else:
        # Direct model object
        print("✓ Model loaded successfully")
        return model_data, None


def fetch_observation_data(target_date: date_type, cutoff_hour: int = 12, allow_fallback: bool = True) -> Optional[Tuple[pd.DataFrame, date_type]]:
    """
    Fetch IEM time series observations for the target date up to cutoff hour.

    Intelligently chooses the best API:
    - For data >24hrs old: Uses 1-minute API (complete sub-hourly data)
    - For data <24hrs old: Uses MADIS API with Celsius workaround

    Args:
        target_date: Date to fetch observations for
        cutoff_hour: Only fetch observations before this hour
        allow_fallback: If True and no data exists for target_date, uses most recent available data

    Returns:
        Tuple of (DataFrame with time series observations, actual date used)
        Returns None if no data can be fetched
    """
    print(f"\n{'='*80}")
    print(f"FETCHING OBSERVATIONS FOR {target_date}")
    print(f"{'='*80}")

    # Check if target date is in the future
    today = datetime.now().date()
    if target_date > today:
        if allow_fallback:
            print(f"⚠ Target date {target_date} is in the future (today is {today})")
            print(f"  Will use most recent available observations (yesterday)")
            target_date = today - timedelta(days=1)
        else:
            print(f"✗ Error: Cannot fetch observations for future date {target_date}")
            print(f"  Today is {today}")
            return None

    # For today, check if it's past the cutoff hour
    if target_date == today:
        current_hour = datetime.now().hour
        if current_hour < cutoff_hour:
            print(f"⚠ Warning: Current time is {current_hour:02d}:xx, before cutoff hour {cutoff_hour:02d}:00")
            print(f"  Prediction will use limited observations from this morning")

    iem = IEMDataAPI(station_id="KDEN")
    date_str = target_date.strftime("%Y-%m-%d")

    # Determine how old the data is
    data_age_hours = (datetime.now() - datetime.combine(target_date, datetime.min.time())).total_seconds() / 3600

    # Choose API based on data age
    if data_age_hours > 28:
        # Use 1-minute API for historical data (>28 hours old)
        print(f"\n📊 Using 1-minute API (data is {data_age_hours:.1f} hours old)")
        df_obs = iem.fetch_oneminute_observations(
            start_date=date_str,
            end_date=date_str,
            sample_interval="5min"
        )
    else:
        # Use NWS API for recent data (<28 hours old) - provides 5-min + hourly
        print(f"\n📊 Using NWS API (data is {data_age_hours:.1f} hours old)")

        # Set time bounds for the target date
        start_time = datetime.combine(target_date, datetime.min.time())
        end_time = datetime.combine(target_date, datetime.min.time().replace(hour=cutoff_hour))

        df_obs = iem.fetch_nws_observations(
            limit=400,
            start_time=start_time,
            end_time=end_time
        )

        # Also fetch hourly METAR (types 1 and 2) to ensure we don't miss the actual high
        print(f"\n📊 Supplementing with hourly METAR (types 1 & 2) for completeness")
        df_metar = iem.fetch_observations(
            start_date=date_str,
            end_date=date_str,
            include_hourly=True,
            include_5min=True
        )

        # Combine NWS and METAR data, removing duplicates
        if df_metar is not None and not df_metar.empty:
            df_metar = df_metar[df_metar['valid'].dt.hour < cutoff_hour].copy()
            if df_obs is not None and not df_obs.empty:
                # Combine and remove duplicates based on timestamp
                df_obs = pd.concat([df_obs, df_metar], ignore_index=True)
                df_obs = df_obs.sort_values('valid').drop_duplicates(subset='valid', keep='first').reset_index(drop=True)
                print(f"  ✓ Combined: {len(df_obs)} total observations after deduplication")
            else:
                df_obs = df_metar

    if df_obs is None or df_obs.empty:
        if allow_fallback:
            print(f"⚠ No observations found for {target_date}")
            print(f"  Falling back to previous day's observations")
            fallback_date = target_date - timedelta(days=1)
            # Recursive call with fallback disabled to prevent infinite loop
            return fetch_observation_data(fallback_date, cutoff_hour=23, allow_fallback=False)
        else:
            print(f"✗ Error: No observations found for {target_date}")
            return None

    # Filter to observations before cutoff hour
    df_obs = df_obs[df_obs['valid'].dt.hour < cutoff_hour].copy()

    if df_obs.empty:
        if allow_fallback:
            print(f"⚠ No observations before {cutoff_hour:02d}:00 on {target_date}")
            print(f"  Falling back to previous day's observations")
            fallback_date = target_date - timedelta(days=1)
            return fetch_observation_data(fallback_date, cutoff_hour=23, allow_fallback=False)
        else:
            print(f"✗ Error: No observations before {cutoff_hour:02d}:00 on {target_date}")
            return None

    # Prepare temperature data
    df_obs['temp_f_cleaned'] = df_obs['tmpf']
    df_obs['date'] = df_obs['valid'].dt.date

    print(f"\n✓ Retrieved {len(df_obs)} observations before {cutoff_hour:02d}:00")
    print(f"  Time range: {df_obs['valid'].min()} to {df_obs['valid'].max()}")
    print(f"  Temperature range: {df_obs['tmpf'].min():.1f}°F to {df_obs['tmpf'].max():.1f}°F")

    # Check for available weather variables
    weather_vars = ['dwpf', 'sknt', 'relh', 'p01i']
    available_vars = [v for v in weather_vars if v in df_obs.columns and df_obs[v].notna().any()]

    if available_vars:
        print(f"  Weather variables available: {', '.join(available_vars)}")

    # Export all observations to CSV for verification
    export_df = df_obs.copy()
    export_df['date'] = export_df['valid'].dt.date
    export_df['time'] = export_df['valid'].dt.time
    export_df['temperature_f'] = export_df['tmpf']
    export_df['temperature_c'] = (export_df['tmpf'] - 32) * 5/9

    export_cols = ['date', 'time', 'temperature_f', 'temperature_c']
    actual_date_used = df_obs['valid'].dt.date.iloc[0] if not df_obs.empty else target_date
    export_path = f"observations_{actual_date_used}_before_{cutoff_hour:02d}00.csv"
    export_df[export_cols].to_csv(export_path, index=False)
    print(f"\n✓ Exported all {len(export_df)} observations to: {export_path}")

    return df_obs, actual_date_used


def fetch_lag_features(target_date: date_type, num_lags: int = 3) -> Optional[pd.DataFrame]:
    """
    Fetch actual TMAX for previous N days from IEM daily summaries.

    Uses 1-minute API for complete sub-hourly data to accurately calculate daily highs.

    Args:
        target_date: Date we're predicting for
        num_lags: Number of previous days to fetch

    Returns:
        DataFrame with dates and TMAX values for previous days
    """
    print(f"\n{'='*80}")
    print(f"FETCHING LAG FEATURES (Previous {num_lags} Days)")
    print(f"{'='*80}")

    # Calculate date range for lags
    end_date = target_date - timedelta(days=1)  # Previous day (exclude target date)
    start_date = target_date - timedelta(days=num_lags)

    print(f"\nFetching daily highs from {start_date} to {end_date}")

    iem = IEMDataAPI(station_id="KDEN")

    # Determine age of the most recent lag day (yesterday)
    data_age_hours = (datetime.now() - datetime.combine(end_date, datetime.min.time())).total_seconds() / 3600

    all_data = []

    # Fetch data for each day in the lag period
    current_date = start_date
    while current_date <= end_date:
        date_str = current_date.strftime("%Y-%m-%d")
        day_age_hours = (datetime.now() - datetime.combine(current_date, datetime.min.time())).total_seconds() / 3600

        if day_age_hours > 28:
            # Use 1-minute API for older data
            print(f"\n📊 {current_date}: Using 1-minute API ({day_age_hours:.1f} hours old)")
            df_day = iem.fetch_oneminute_observations(
                start_date=date_str,
                end_date=date_str,
                sample_interval="5min"
            )
            
            # Fallback to regular METAR if 1-minute API returns nothing
            if df_day is None or df_day.empty:
                print(f"  ↳ Falling back to METAR observations")
                df_day = iem.fetch_observations(
                    start_date=date_str,
                    end_date=date_str,
                    include_hourly=True,
                    include_5min=True
                )
        else:
            # Use NWS API for recent data + supplement with METAR
            print(f"\n📊 {current_date}: Using NWS API + METAR ({day_age_hours:.1f} hours old)")

            start_time = datetime.combine(current_date, datetime.min.time())
            end_time = datetime.combine(current_date, datetime.max.time())

            df_day = iem.fetch_nws_observations(
                limit=400,
                start_time=start_time,
                end_time=end_time
            )

            # Supplement with METAR types 1 and 2
            df_metar = iem.fetch_observations(
                start_date=date_str,
                end_date=date_str,
                include_hourly=True,
                include_5min=True
            )

            # Combine and deduplicate
            if df_metar is not None and not df_metar.empty:
                if df_day is not None and not df_day.empty:
                    df_day = pd.concat([df_day, df_metar], ignore_index=True)
                    df_day = df_day.sort_values('valid').drop_duplicates(subset='valid', keep='first').reset_index(drop=True)
                else:
                    df_day = df_metar

        if df_day is not None and not df_day.empty:
            all_data.append(df_day)

        current_date += timedelta(days=1)

    if not all_data:
        print(f"✗ Error: Could not fetch lag data for {start_date} to {end_date}")
        return None

    # Combine all days
    df_lag = pd.concat(all_data, ignore_index=True)

    # Export all lag period observations to CSV for verification
    export_lag_df = df_lag.copy()
    export_lag_df['date'] = export_lag_df['valid'].dt.date
    export_lag_df['time'] = export_lag_df['valid'].dt.time
    export_lag_df['temperature_f'] = export_lag_df['tmpf']
    export_lag_df['temperature_c'] = (export_lag_df['tmpf'] - 32) * 5/9

    export_cols = ['date', 'time', 'temperature_f', 'temperature_c']
    export_path = f"lag_observations_{start_date}_to_{end_date}.csv"
    export_lag_df[export_cols].to_csv(export_path, index=False)
    print(f"\n✓ Exported all {len(export_lag_df)} lag period observations to: {export_path}")

    # Calculate daily max temperature
    df_lag['date'] = df_lag['valid'].dt.date
    daily_highs = df_lag.groupby('date')['tmpf'].max().reset_index()
    daily_highs.columns = ['date', 'TMAX']

    print(f"\n✓ Retrieved daily highs for {len(daily_highs)} days:")
    print(f"{'Date':<15} {'Daily High (°F)':<20} {'Daily High (°C)':<20}")
    print(f"{'-'*55}")
    for _, row in daily_highs.iterrows():
        temp_c = (row['TMAX'] - 32) * 5/9
        print(f"{str(row['date']):<15} {row['TMAX']:>6.1f}°F{'':<13} {temp_c:>6.1f}°C")

    # Show how daily high is calculated for each day
    print(f"\n{'='*80}")
    print(f"DAILY HIGH CALCULATION DETAILS")
    print(f"{'='*80}")
    for date in daily_highs['date'].values:
        day_data = df_lag[df_lag['date'] == date]
        max_temp = day_data['tmpf'].max()
        max_time = day_data.loc[day_data['tmpf'].idxmax(), 'valid']
        num_obs = len(day_data)
        print(f"\n{date}:")
        print(f"  Number of observations: {num_obs}")
        print(f"  Daily high: {max_temp:.1f}°F at {max_time.strftime('%H:%M:%S')}")
        print(f"  Temperature range: {day_data['tmpf'].min():.1f}°F to {day_data['tmpf'].max():.1f}°F")

    return daily_highs


def fetch_forecast_data(target_date: date_type) -> Optional[pd.DataFrame]:
    """
    Fetch forecast data for the target date.
    - For today: Uses current forecast
    - For past dates: Uses historical forecast

    Args:
        target_date: Date to fetch forecast for

    Returns:
        DataFrame with forecast data for all models
    """
    print(f"\n{'='*80}")
    print(f"FETCHING FORECAST DATA FOR {target_date}")
    print(f"{'='*80}")

    collector = DailyForecastCollector()
    today = datetime.now().date()

    if target_date >= today:
        # Use current forecast - GFS only to match training data
        print(f"\nFetching CURRENT GFS forecast (target date is today or future)")
        print(f"  Using GFS model only (matches training configuration)")
        df_forecast = collector.fetch_current_multi_model_forecast(
            models=['gfs_seamless'],
            forecast_days=7
        )
    else:
        # Use historical forecast - GFS only to match training data
        print(f"\nFetching HISTORICAL GFS forecast for {target_date}")
        print(f"  Using GFS model only (matches training configuration)")
        date_str = target_date.strftime("%Y-%m-%d")
        df_forecast = collector.fetch_openmeteo_multi_model_forecast(
            start_date=date_str,
            end_date=date_str,
            models=['gfs_seamless']
        )

    if df_forecast is None or df_forecast.empty:
        print(f"✗ Error: Could not fetch forecast data for {target_date}")
        return None

    # Filter to target date
    df_forecast['date'] = pd.to_datetime(df_forecast['date']).dt.date
    df_forecast = df_forecast[df_forecast['date'] == target_date].copy()

    if df_forecast.empty:
        print(f"✗ Error: No forecast data available for {target_date}")
        return None

    print(f"\n✓ Retrieved multi-model forecast for {target_date}")

    # Show forecast summary
    forecast_cols = [col for col in df_forecast.columns if '_high' in col and 'ensemble' not in col]
    if forecast_cols:
        print(f"\nModel forecasts:")
        for col in forecast_cols:
            model_name = col.replace('forecast_', '').replace('_high', '')
            print(f"  {model_name}: {df_forecast[col].iloc[0]:.1f}°F")

        # Show ensemble
        if 'forecast_ensemble_high_mean' in df_forecast.columns:
            ensemble_mean = df_forecast['forecast_ensemble_high_mean'].iloc[0]
            ensemble_std = df_forecast['forecast_ensemble_high_std'].iloc[0] if 'forecast_ensemble_high_std' in df_forecast.columns else 0
            print(f"\n  Ensemble mean: {ensemble_mean:.1f}°F (±{ensemble_std:.1f}°F)")

    return df_forecast


def create_features(
    target_date: date_type,
    df_observations: pd.DataFrame,
    df_lag: pd.DataFrame,
    df_forecast: pd.DataFrame,
    cutoff_hour: int = 12
) -> Tuple[pd.DataFrame, list]:
    """
    Create all features required by the model.

    Args:
        target_date: Date to predict for
        df_observations: Time series observations up to cutoff hour
        df_lag: Previous days' TMAX values
        df_forecast: Forecast data for target date
        cutoff_hour: Hour cutoff for observations

    Returns:
        Tuple of (features DataFrame, list of feature names)
    """
    print(f"\n{'='*80}")
    print(f"CREATING FEATURES")
    print(f"{'='*80}")

    fe = TimeSeriesFeatureEngineer(target_column='TMAX')

    # Create features using the feature engineer
    features_df = fe.create_all_features(
        timeseries_df=df_observations,
        daily_df=df_lag,
        forecast_df=df_forecast,
        cutoff_hour=cutoff_hour
    )

    if features_df.empty:
        raise ValueError("Failed to create features")

    # Filter to target date
    features_df['date'] = pd.to_datetime(features_df['date']).dt.date
    features_df = features_df[features_df['date'] == target_date].copy()

    if features_df.empty:
        raise ValueError(f"No features created for target date {target_date}")

    print(f"\n✓ Created {len(features_df.columns)} features for {target_date}")

    # Define expected feature columns (must match training)
    # Updated to match GFS_ONLY training with advanced intraday features
    expected_features = [
        # Basic temperature features
        'temp_max_so_far', 'temp_min_morning', 'temp_mean_morning',
        'temp_std_morning', 'num_obs_morning', 'temp_trend',

        # Advanced intraday features (26 features)
        'temp_max_time', 'time_since_max', 'temp_at_cutoff',
        'temp_mean_last_30min', 'temp_mean_last_60min',
        'temp_change_last_30min', 'temp_change_last_60min',
        'warming_rate_6to9am', 'warming_rate_9to12pm',
        'warming_acceleration', 'max_hourly_warming_rate',
        'is_still_rising', 'temp_slope_recent', 'temp_curvature',
        'temp_mean_6to9am', 'temp_mean_9to12pm',
        'temp_range_6to9am', 'temp_range_9to12pm',
        'temp_std_last_60min', 'temp_coefficient_variation', 'num_temp_increases',
        'temp_at_6am', 'temp_at_7am', 'temp_at_8am',
        'temp_at_9am', 'temp_at_10am', 'temp_at_11am',

        # Temporal features
        'day_of_year', 'month', 'day_of_week',
        'day_of_year_sin', 'day_of_year_cos',
        'month_sin', 'month_cos',

        # Forecast features - GFS only (no ICON/GEM/ensemble in GFS_ONLY mode)
        'forecast_gfs_seamless_high', 'forecast_gfs_seamless_low',
        'forecast_gfs_seamless_precip',
        'forecast_gfs_seamless_weather_code', 'forecast_gfs_seamless_wind',

        # Lag features
        'tmax_lag_1d', 'tmax_lag_2d', 'tmax_lag_3d'
    ]

    # Check for missing features
    missing_features = [f for f in expected_features if f not in features_df.columns]

    if missing_features:
        print(f"\n⚠ Warning: {len(missing_features)} features missing:")
        for feat in missing_features[:10]:  # Show first 10
            print(f"  - {feat}")
        if len(missing_features) > 10:
            print(f"  ... and {len(missing_features) - 10} more")

        # Add missing features with default values (0)
        print(f"\n✓ Filling missing features with default values (0)")
        for feat in missing_features:
            features_df[feat] = 0.0

    print(f"\n✓ Using {len(expected_features)} features for prediction")

    return features_df[expected_features], expected_features


def make_prediction(
    model,
    features: pd.DataFrame,
    feature_names: list,
    target_date: date_type
) -> float:
    """
    Make prediction using the loaded model.

    Args:
        model: Loaded model object
        features: DataFrame with feature values
        feature_names: List of feature column names
        target_date: Date being predicted

    Returns:
        Predicted temperature (°F)
    """
    print(f"\n{'='*80}")
    print(f"MAKING PREDICTION")
    print(f"{'='*80}")

    # Extract feature array
    X = features[feature_names].values

    # Check for missing values
    if pd.isna(X).any():
        missing_mask = pd.isna(X[0])
        missing_features = [feature_names[i] for i, is_missing in enumerate(missing_mask) if is_missing]
        print(f"\n⚠ Warning: Missing values in features:")
        for feat in missing_features:
            print(f"  - {feat}")
        print(f"\nFilling missing values with 0 (may affect prediction accuracy)")
        X = np.nan_to_num(X, nan=0.0)

    # Make prediction
    prediction = model.predict(X)[0]

    print(f"\n{'='*80}")
    print(f"✓ PREDICTION FOR {target_date}")
    print(f"{'='*80}")
    print(f"\nPredicted high temperature: {prediction:.1f}°F")

    # Show key features
    print(f"\nKey features used:")
    key_features = [
        'temp_max_so_far',
        'forecast_ensemble_high_mean',
        'tmax_lag_1d',
        'day_of_year'
    ]

    for feat in key_features:
        if feat in feature_names:
            idx = feature_names.index(feat)
            value = X[0][idx]
            print(f"  {feat}: {value:.2f}")

    return prediction


def find_latest_model(cutoff_hour: int, models_dir: str = "../enhanced_model_with_forecasting/outputs") -> Optional[str]:
    """
    Find the latest trained model for a given cutoff hour.

    Args:
        cutoff_hour: Hour cutoff (7, 9, 12, etc.)
        models_dir: Directory containing model outputs

    Returns:
        Path to the latest model pickle file for the cutoff hour, or None if not found
    """
    import glob

    # Convert to absolute path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, models_dir)

    if not os.path.exists(models_dir):
        print(f"✗ Models directory not found: {models_dir}")
        return None

    # Look for directories matching pattern: YYYYMMDD_HHMMSS_XXhr
    pattern = f"{models_dir}/*_{cutoff_hour:02d}hr"
    matching_dirs = sorted(glob.glob(pattern), reverse=True)

    if not matching_dirs:
        print(f"✗ No model found for cutoff hour {cutoff_hour}hr in {models_dir}")
        print(f"  Available models:")
        all_dirs = sorted(glob.glob(f"{models_dir}/*hr"), reverse=True)
        for d in all_dirs:
            print(f"    - {os.path.basename(d)}")
        return None

    # Get the latest directory
    latest_dir = matching_dirs[0]

    # Look for pickle file in the directory
    pickle_files = glob.glob(f"{latest_dir}/*.pkl")

    if not pickle_files:
        print(f"✗ No pickle file found in {latest_dir}")
        return None

    model_path = pickle_files[0]
    print(f"\n✓ Auto-selected model for {cutoff_hour}hr cutoff:")
    print(f"  {model_path}")

    return model_path


def save_prediction(
    target_date: date_type,
    prediction: float,
    actual: Optional[float] = None,
    output_file: str = "predictions_log.csv"
) -> None:
    """
    Save prediction to CSV log file.

    Args:
        target_date: Date of prediction
        prediction: Predicted temperature
        actual: Actual temperature (if known)
        output_file: Path to output CSV file
    """
    # Create prediction record
    record = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'target_date': target_date,
        'predicted_high': prediction,
        'actual_high': actual if actual is not None else np.nan,
        'error': (prediction - actual) if actual is not None else np.nan,
        'abs_error': abs(prediction - actual) if actual is not None else np.nan
    }

    # Load existing log or create new
    if os.path.exists(output_file):
        df_log = pd.read_csv(output_file)
        df_log = pd.concat([df_log, pd.DataFrame([record])], ignore_index=True)
    else:
        df_log = pd.DataFrame([record])

    # Save
    df_log.to_csv(output_file, index=False)
    print(f"\n✓ Prediction saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Predict daily high temperature using enhanced model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use 7am model (if calling at 7am)
  python predict_with_enhanced_model.py --cutoff-hour 7

  # Use 9am model (if calling at 9am)
  python predict_with_enhanced_model.py --cutoff-hour 9

  # Use 12pm model (default, if calling at noon)
  python predict_with_enhanced_model.py --cutoff-hour 12

  # Predict for specific date with actual temperature for validation
  python predict_with_enhanced_model.py --date 2025-12-25 --cutoff-hour 12 --actual 45.5

The script automatically finds the latest trained model for the specified cutoff hour.
        """
    )
    parser.add_argument(
        '--date',
        type=str,
        help='Date to predict (YYYY-MM-DD). Default: today',
        default=None
    )
    parser.add_argument(
        '--cutoff-hour',
        type=int,
        help='Hour cutoff for observations (7, 9, or 12). Determines which model to use. Default: 12',
        choices=[7, 9, 12],
        default=12
    )
    parser.add_argument(
        '--model',
        type=str,
        help='Path to trained model pickle file (optional, auto-detects based on cutoff-hour if not specified)',
        default=None
    )
    parser.add_argument(
        '--actual',
        type=float,
        help='Actual temperature (if known) for error calculation',
        default=None
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output CSV file for predictions log',
        default='predictions_log.csv'
    )

    args = parser.parse_args()

    # Parse target date
    if args.date:
        target_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    else:
        target_date = datetime.now().date()

    # Get current time info for context
    current_hour = datetime.now().hour
    current_time_str = datetime.now().strftime("%H:%M")

    print("=" * 80)
    print("ENHANCED MODEL PREDICTION")
    print("=" * 80)
    print(f"\nCurrent time: {current_time_str} Mountain Time")
    print(f"Target date: {target_date}")
    print(f"Cutoff hour: {args.cutoff_hour:02d}:00 Mountain Time")

    # Warn if using cutoff hour in the future
    if current_hour < args.cutoff_hour and target_date == datetime.now().date():
        print(f"\n⚠ WARNING: Current time ({current_time_str}) is before cutoff hour ({args.cutoff_hour:02d}:00)")
        print(f"  Predictions will use incomplete morning data")
        print(f"  Consider using --cutoff-hour {current_hour} for more accurate predictions")

    # Auto-detect model if not specified
    if args.model is None:
        model_path = find_latest_model(args.cutoff_hour)
        if model_path is None:
            print("\n✗ Could not find model. Use --model to specify a model path manually.")
            return
    else:
        model_path = args.model
        print(f"\n✓ Using specified model: {model_path}")

    try:
        # Load model
        model, model_feature_names = load_model(model_path)

        # Verify data sources
        print("\n" + "=" * 80)
        print("DATA SOURCES VERIFICATION")
        print("=" * 80)
        print("\n✓ Observations: NWS API (most up-to-date, <24hr) + 1-minute API (>24hr)")
        print("✓ Forecasts: OpenMeteo Current API (most up-to-date, live forecasts)")
        print("✓ Lag features: IEM API (historical daily highs)")

        # Fetch all required data
        result = fetch_observation_data(target_date, args.cutoff_hour)
        if result is None:
            print("\n✗ Failed to fetch observations. Cannot proceed.")
            return

        df_observations, obs_date_used = result
        if obs_date_used != target_date:
            print(f"\n⚠ NOTE: Using observations from {obs_date_used} (no data available for {target_date} yet)")
            print(f"  This is normal when predicting before data is available for the target date")
            # Update the date column to target_date so feature creation associates features correctly
            df_observations['date'] = target_date

        df_lag = fetch_lag_features(target_date, num_lags=3)
        if df_lag is None:
            print("\n✗ Failed to fetch lag features. Cannot proceed.")
            return

        df_forecast = fetch_forecast_data(target_date)
        if df_forecast is None:
            print("\n✗ Failed to fetch forecast data. Cannot proceed.")
            return

        # Create features
        features, feature_names = create_features(
            target_date,
            df_observations,
            df_lag,
            df_forecast,
            args.cutoff_hour
        )

        # Use model's feature names if available (from pickle file)
        if model_feature_names is not None:
            print(f"\n✓ Using {len(model_feature_names)} features from model training")
            feature_names = model_feature_names

        # Make prediction
        prediction = make_prediction(model, features, feature_names, target_date)

        # Save prediction
        save_prediction(
            target_date,
            prediction,
            actual=args.actual,
            output_file=args.output
        )

        if args.actual is not None:
            error = prediction - args.actual
            abs_error = abs(error)
            print(f"\nActual high: {args.actual:.1f}°F")
            print(f"Error: {error:+.1f}°F (MAE: {abs_error:.1f}°F)")

        print("\n" + "=" * 80)
        print("✓ PREDICTION COMPLETE")
        print("=" * 80)

    except KeyboardInterrupt:
        print("\n\nPrediction interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
