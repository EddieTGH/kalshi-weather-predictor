"""
5-Minute Observation Training Data Collection Pipeline

Modular 5-step pipeline to collect and prepare training data:
1. Fetch wethr.net 5-min observations
2. Extract daily highs + crosscheck with ground truth
3. Fetch OpenMeteo hourly forecasts
4. Interpolate forecasts to 5-min + calculate offsets
5. Calculate intraday stats + lag adjustment features

Usage:
    python collect_5min_training_data.py --cutoff_hour 12
    python collect_5min_training_data.py --cutoff_hour 12 --step 1  # Run only step 1
"""

import pandas as pd
import numpy as np
import os
import sys
import argparse
from datetime import datetime, timedelta
from scipy.interpolate import PchipInterpolator

# Add parent directory to path for shared imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import config
from wethr_net_api import WethrNetAPI
from models.shared.timeseries_features import TimeSeriesFeatureEngineer
from forecast_collector import ForecastCollector


# ================================================================
# STEP 1: FETCH WETHR.NET 5-MIN OBSERVATIONS
# ================================================================
def step1_fetch_wethrnet_observations(start_date, end_date):
    """
    Fetch all 5-minute observations from wethr.net

    Args:
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format

    Saves:
        data/raw_5min_wethrnet.csv with columns:
            - date: Date of observation
            - local_time: Full datetime
            - temperature_fahrenheit: Temperature in °F
            - obs_count_for_day: Number of observations for that day
            - is_incomplete: True if obs_count < 280
    """
    print("\n" + "=" * 80)
    print("STEP 1: FETCHING WETHR.NET 5-MIN OBSERVATIONS")
    print("=" * 80)

    # Initialize API client
    api = WethrNetAPI(
        csrf_token=config.WETHR_NET_TOKEN,
        cookie=config.WETHR_NET_COOKIE,
        base_url=config.WETHR_NET_BASE_URL,
        station_code=config.STATION_ID
    )

    # Fetch observations
    df = api.fetch_5min_observations(start_date, end_date)

    if df is None or df.empty:
        print("✗ Failed to fetch observations")
        return False

    # Add date column
    df['date'] = df['datetime'].dt.date

    # Count observations per day
    obs_counts = df.groupby('date').size().reset_index(name='obs_count_for_day')
    df = df.merge(obs_counts, on='date', how='left')

    # Flag incomplete days (< 280 observations)
    df['is_incomplete'] = df['obs_count_for_day'] < config.MIN_OBSERVATIONS_PER_DAY

    # Rename column for consistency
    df = df.rename(columns={'temperature_f': 'temperature_fahrenheit'})

    # Save to CSV
    output_path = os.path.join(config.OUTPUT_DIR, 'raw_5min_wethrnet.csv')
    df.to_csv(output_path, index=False)

    # Print summary
    total_days = df['date'].nunique()
    complete_days = (~df['is_incomplete']).groupby(df['date']).first().sum()
    incomplete_days = total_days - complete_days

    print(f"\n  ✓ Saved to: {output_path}")
    print(f"  Total observations: {len(df):,}")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"  Complete days: {complete_days} ({complete_days/total_days*100:.1f}%)")
    print(f"  Incomplete days: {incomplete_days} ({incomplete_days/total_days*100:.1f}%)")

    return True


# ================================================================
# STEP 2: EXTRACT DAILY HIGHS + CROSSCHECK
# ================================================================
def step2_extract_daily_highs():
    """
    Calculate daily highs from wethr.net and crosscheck with ground truth

    Loads:
        data/raw_5min_wethrnet.csv
        ../data/raw_weather_data.csv (TMAX column)

    Saves:
        data/wethr_net_daily_highs.csv with columns:
            - date: Date
            - daily_high_wethrnet: Max temp from 5-min observations
            - TMAX: Ground truth from raw_weather_data.csv
            - mismatch: Absolute difference between wethrnet and TMAX
            - has_mismatch: True if mismatch > 2°F
            - confirmed_high: TMAX (used as ground truth)
    """
    print("\n" + "=" * 80)
    print("STEP 2: EXTRACT DAILY HIGHS + CROSSCHECK WITH GROUND TRUTH")
    print("=" * 80)

    # Load wethr.net observations
    wethrnet_path = os.path.join(config.OUTPUT_DIR, 'raw_5min_wethrnet.csv')
    if not os.path.exists(wethrnet_path):
        print(f"✗ Error: {wethrnet_path} not found. Run Step 1 first.")
        return False

    df = pd.read_csv(wethrnet_path)
    df['date'] = pd.to_datetime(df['date']).dt.date

    # Calculate daily high from wethr.net
    daily_highs = df.groupby('date')['temperature_fahrenheit'].max().reset_index()
    daily_highs.columns = ['date', 'daily_high_wethrnet']

    # Load ground truth from raw_weather_data.csv
    raw_weather_path = config.RAW_WEATHER_DATA_PATH
    if not os.path.exists(raw_weather_path):
        print(f"✗ Error: {raw_weather_path} not found")
        return False

    df_ground_truth = pd.read_csv(raw_weather_path)[['date', 'TMAX']]
    df_ground_truth['date'] = pd.to_datetime(df_ground_truth['date']).dt.date

    # Merge
    df_merged = daily_highs.merge(df_ground_truth, on='date', how='left')

    # Calculate mismatch
    df_merged['mismatch'] = abs(df_merged['daily_high_wethrnet'] - df_merged['TMAX'])
    df_merged['has_mismatch'] = df_merged['mismatch'] > 2.0

    # Use TMAX as confirmed_high (ground truth)
    df_merged['confirmed_high'] = df_merged['TMAX']

    # Save
    output_path = os.path.join(config.OUTPUT_DIR, 'wethr_net_daily_highs.csv')
    df_merged.to_csv(output_path, index=False)

    # Print summary
    total_days = len(df_merged)
    mismatch_count = df_merged['has_mismatch'].sum()
    mismatch_rate = mismatch_count / total_days * 100

    print(f"\n  ✓ Saved to: {output_path}")
    print(f"  Total days: {total_days}")
    print(f"  Days with mismatch > 2°F: {mismatch_count} ({mismatch_rate:.1f}%)")

    if mismatch_count > 0:
        print(f"\n  Largest mismatches:")
        top_mismatches = df_merged.nlargest(5, 'mismatch')[['date', 'daily_high_wethrnet', 'TMAX', 'mismatch']]
        print(top_mismatches.to_string(index=False))

    if mismatch_rate > 5:
        print(f"\n  ⚠ WARNING: Mismatch rate > 5% - investigate data quality")

    return True


# ================================================================
# STEP 3: FETCH OPENMETEO FORECASTS
# ================================================================
def step3_fetch_openmeteo_forecasts(start_date, end_date):
    """
    Fetch hourly forecasts from OpenMeteo for all models

    Args:
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format

    Saves:
        data/openmeteo_forecasts.csv with columns:
            - datetime: Hour timestamp
            - gfs_hrrr_temp: GFS HRRR model temp
            - ncep_nbm_conus_temp: NCEP NBM CONUS temp
            - gfs_seamless_temp: GFS Seamless temp
            - ensemble_temp_mean: Mean of all models
            - ensemble_temp_std: Std dev of all models
    """
    print("\n" + "=" * 80)
    print("STEP 3: FETCHING OPENMETEO HOURLY FORECASTS")
    print("=" * 80)

    # Initialize collector
    collector = ForecastCollector(lat=config.LATITUDE, lon=config.LONGITUDE)

    # Fetch forecasts
    df = collector.fetch_all_forecasts(
        start_date=start_date,
        end_date=end_date
    )

    if df is None or df.empty:
        print("✗ Failed to fetch forecasts")
        return False

    # Save to CSV
    output_path = os.path.join(config.OUTPUT_DIR, 'openmeteo_forecasts.csv')
    df.to_csv(output_path, index=False)

    # Print summary
    print(f"\n  ✓ Saved to: {output_path}")
    print(f"  Total hourly forecasts: {len(df):,}")
    print(f"  Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    print(f"  Models: {[col for col in df.columns if col.endswith('_temp')]}")

    return True


# ================================================================
# STEP 4: INTERPOLATE FORECASTS TO 5-MIN + CALCULATE OFFSETS
# ================================================================
def step4_interpolate_and_calculate_offsets(cutoff_hour):
    """
    PCHIP interpolate hourly forecasts to 5-minute intervals
    and calculate offsets between actual and forecasted temps

    Args:
        cutoff_hour: Only process observations before this hour

    Loads:
        data/raw_5min_wethrnet.csv
        data/openmeteo_forecasts.csv

    Saves:
        data/offsets_forecasts_observations_5min.csv with columns:
            - date: Date
            - time: Time in HH:MM:SS format (e.g., 12:30:00, 17:25:00)
            - actual_temp: Actual temperature from wethr.net
            - forecasted_temp: Interpolated forecast temp
            - offset: actual_temp - forecasted_temp
    """
    print("\n" + "=" * 80)
    print("STEP 4: INTERPOLATE FORECASTS TO 5-MIN + CALCULATE OFFSETS")
    print("=" * 80)

    # Load observations
    obs_path = os.path.join(config.OUTPUT_DIR, 'raw_5min_wethrnet.csv')
    if not os.path.exists(obs_path):
        print(f"✗ Error: {obs_path} not found. Run Step 1 first.")
        return False

    df_obs = pd.read_csv(obs_path)
    df_obs['datetime'] = pd.to_datetime(df_obs['datetime'])
    df_obs['date'] = df_obs['datetime'].dt.date
    df_obs['hour'] = df_obs['datetime'].dt.hour
    df_obs['minute'] = df_obs['datetime'].dt.minute
    df_obs['fractional_time'] = df_obs['hour'] + df_obs['minute'] / 60.0

    # Create time string in HH:MM:SS format
    df_obs['time_str'] = df_obs['datetime'].dt.strftime('%H:%M:%S')

    # Filter to before cutoff (use 24 for full day)
    df_obs = df_obs[df_obs['hour'] < 24]

    # Load forecasts
    forecast_path = os.path.join(config.OUTPUT_DIR, 'openmeteo_forecasts.csv')
    if not os.path.exists(forecast_path):
        print(f"✗ Error: {forecast_path} not found. Run Step 3 first.")
        return False

    df_forecasts = pd.read_csv(forecast_path)
    df_forecasts['datetime'] = pd.to_datetime(df_forecasts['datetime'])
    df_forecasts['date'] = df_forecasts['datetime'].dt.date
    df_forecasts['hour'] = df_forecasts['datetime'].dt.hour

    # Select baseline model for interpolation
    baseline_col = config.BASELINE_MODEL_FOR_LAGS
    print(f"\n  Using baseline model: {baseline_col}")

    # Interpolate for each day
    interpolated_rows = []
    dates = sorted(df_obs['date'].unique())

    print(f"  Interpolating {len(dates)} days...")

    for date in dates:
        # Get hourly forecasts for this day
        day_forecasts = df_forecasts[df_forecasts['date'] == date].sort_values('hour')

        if day_forecasts.empty or baseline_col not in day_forecasts.columns:
            continue

        # Also get next day's midnight (00:00) forecast to interpolate up to 23:55
        next_date = pd.Timestamp(date) + pd.Timedelta(days=1)
        next_day_midnight = df_forecasts[
            (df_forecasts['date'] == next_date.date()) &
            (df_forecasts['hour'] == 0)
        ]

        # Extract hourly temps for current day
        hourly_times = day_forecasts['hour'].values.tolist()
        hourly_temps = day_forecasts[baseline_col].values.tolist()

        # Add next day's midnight as hour 24 if available
        if not next_day_midnight.empty and baseline_col in next_day_midnight.columns:
            midnight_temp = next_day_midnight[baseline_col].iloc[0]
            if not np.isnan(midnight_temp):
                hourly_times.append(24)
                hourly_temps.append(midnight_temp)

        hourly_times = np.array(hourly_times)
        hourly_temps = np.array(hourly_temps)

        # Remove NaN values
        valid_mask = ~np.isnan(hourly_temps)
        if valid_mask.sum() < 2:
            continue

        hourly_times = hourly_times[valid_mask]
        hourly_temps = hourly_temps[valid_mask]

        # Create PCHIP interpolator
        pchip = PchipInterpolator(hourly_times, hourly_temps)

        # Get 5-min observation times for this day
        day_obs = df_obs[df_obs['date'] == date]

        # Interpolate to each observation time
        for _, obs_row in day_obs.iterrows():
            obs_time = obs_row['fractional_time']

            # Only interpolate within observed hourly range
            if obs_time < hourly_times.min() or obs_time > hourly_times.max():
                continue

            forecasted_temp = float(pchip(obs_time))

            interpolated_rows.append({
                'date': date,
                'time': obs_row['time_str'],
                'actual_temp': obs_row['temperature_fahrenheit'],
                'forecasted_temp': forecasted_temp,
                'offset': obs_row['temperature_fahrenheit'] - forecasted_temp
            })

    # Create DataFrame
    df_offsets = pd.DataFrame(interpolated_rows)

    if df_offsets.empty:
        print("✗ No interpolated data generated")
        return False

    # Save
    output_path = os.path.join(config.OUTPUT_DIR, 'offsets_forecasts_observations_5min.csv')
    df_offsets.to_csv(output_path, index=False)

    # Print summary
    print(f"\n  ✓ Saved to: {output_path}")
    print(f"  Total 5-min offsets: {len(df_offsets):,}")
    print(f"  Date range: {df_offsets['date'].min()} to {df_offsets['date'].max()}")
    print(f"  Avg offset: {df_offsets['offset'].mean():.2f}°F")
    print(f"  Offset std dev: {df_offsets['offset'].std():.2f}°F")

    return True


# ================================================================
# STEP 5: CALCULATE INTRADAY STATS + LAG FEATURES
# ================================================================
def step5_calculate_features(cutoff_hour):
    """
    Calculate comprehensive feature set including:
    - Intraday stats (32+ features from TimeSeriesFeatureEngineer)
    - Lag adjustment features (6 features)
    - Daily forecast highs (5 features)
    - Seasonal features (7 features)
    - Target: confirmed_high

    Args:
        cutoff_hour: Hour of day to use as cutoff

    Loads:
        data/offsets_forecasts_observations_5min.csv
        data/openmeteo_forecasts.csv
        data/wethr_net_daily_highs.csv

    Saves:
        data/intraday_stats.csv (one row per day with 50+ features)
        data/dropped_dates.log (dates excluded due to missing data)
    """
    print("\n" + "=" * 80)
    print("STEP 5: CALCULATE INTRADAY STATS + LAG FEATURES")
    print("=" * 80)

    # ================================================================
    # A. Load offsets data
    # ================================================================
    offsets_path = os.path.join(config.OUTPUT_DIR, 'offsets_forecasts_observations_5min.csv')
    if not os.path.exists(offsets_path):
        print(f"✗ Error: {offsets_path} not found. Run Step 4 first.")
        return False

    df_offsets = pd.read_csv(offsets_path)
    df_offsets['date'] = pd.to_datetime(df_offsets['date'])

    # ================================================================
    # B. Prepare for TimeSeriesFeatureEngineer
    # ================================================================
    # Need columns: valid (datetime), temp_f_cleaned (temperature)
    df_obs = df_offsets.copy()
    # Combine date and time strings to create datetime
    df_obs['valid'] = pd.to_datetime(
        df_obs['date'].astype(str) + ' ' + df_obs['time']
    )
    df_obs['temp_f_cleaned'] = df_obs['actual_temp']

    print("\n  Calculating intraday stats using TimeSeriesFeatureEngineer...")
    fe = TimeSeriesFeatureEngineer(target_column='confirmed_high')

    intraday_stats = fe.calculate_intraday_stats(
        df_obs,
        date_col='date',
        temp_col='temp_f_cleaned',
        cutoff_hour=cutoff_hour
    )

    print(f"  ✓ Calculated {len(intraday_stats.columns)} intraday stat features")

    # ================================================================
    # C. Calculate lag adjustment features
    # ================================================================
    print("\n  Calculating lag adjustment features...")

    # Load forecasts to get daily highs
    forecast_path = os.path.join(config.OUTPUT_DIR, 'openmeteo_forecasts.csv')
    df_forecasts = pd.read_csv(forecast_path)
    df_forecasts['datetime'] = pd.to_datetime(df_forecasts['datetime'])
    df_forecasts['date'] = pd.to_datetime(df_forecasts['datetime'].dt.date)

    baseline_col = config.BASELINE_MODEL_FOR_LAGS

    # Calculate daily high forecast for each day
    daily_high_forecasts = df_forecasts.groupby('date')[baseline_col].max().reset_index()
    daily_high_forecasts.columns = ['date', 'daily_high_forecast']

    # Function to calculate lag feature
    def calc_lag_feature(date, lag_n):
        # Get offsets for this day before cutoff
        day_offsets = df_offsets[df_offsets['date'] == date].copy()

        # Parse time string to extract hour for filtering
        day_offsets['hour'] = pd.to_datetime(day_offsets['time'], format='%H:%M:%S').dt.hour
        day_offsets = day_offsets[day_offsets['hour'] < cutoff_hour].sort_values('time')

        if len(day_offsets) < lag_n:
            return np.nan

        # Get last N offsets
        last_n_offsets = day_offsets['offset'].tail(lag_n)
        avg_offset = last_n_offsets.mean()

        # Get daily high forecast
        daily_high = daily_high_forecasts[daily_high_forecasts['date'] == date]['daily_high_forecast']

        if daily_high.empty:
            return np.nan

        return avg_offset + daily_high.iloc[0]

    # Calculate each lag feature
    for lag_n in config.LAG_INTERVALS:
        print(f"  Computing lag_{lag_n}...")
        intraday_stats[f'lag_{lag_n}'] = intraday_stats['date'].apply(
            lambda d: calc_lag_feature(d, lag_n)
        )

    print(f"  ✓ Calculated {len(config.LAG_INTERVALS)} lag features")

    # ================================================================
    # D. Add daily high forecasts from all models
    # ================================================================
    print("\n  Adding daily high forecasts from all models...")

    df_daily_forecasts = df_forecasts.groupby('date').agg({
        'gfs_hrrr_temp': 'max',
        'ncep_nbm_conus_temp': 'max',
        'gfs_seamless_temp': 'max',
        'ensemble_temp_mean': 'max',
        'ensemble_temp_std': 'mean'
    }).reset_index()

    df_daily_forecasts.columns = [
        'date',
        'forecast_gfs_hrrr_high',
        'forecast_ncep_nbm_conus_high',
        'forecast_gfs_seamless_high',
        'forecast_ensemble_high_mean',
        'forecast_ensemble_high_std'
    ]

    intraday_stats = intraday_stats.merge(df_daily_forecasts, on='date', how='left')
    print(f"  ✓ Added 5 daily forecast features")

    # ================================================================
    # E. Add seasonal features
    # ================================================================
    print("\n  Adding seasonal features...")
    intraday_stats = fe.create_temporal_features(intraday_stats, date_col='date')
    print(f"  ✓ Added seasonal features")

    # ================================================================
    # F. Add confirmed_high target
    # ================================================================
    highs_path = os.path.join(config.OUTPUT_DIR, 'wethr_net_daily_highs.csv')
    df_confirmed = pd.read_csv(highs_path)[['date', 'confirmed_high']]
    df_confirmed['date'] = pd.to_datetime(df_confirmed['date'])

    intraday_stats = intraday_stats.merge(df_confirmed, on='date', how='left')

    # ================================================================
    # G. Handle missing data
    # ================================================================
    print("\n  Checking for missing data...")

    # Show which columns have missing data
    missing_counts = intraday_stats.isnull().sum()
    columns_with_missing = missing_counts[missing_counts > 0].sort_values(ascending=False)

    if len(columns_with_missing) > 0:
        print(f"\n  Columns with missing data (out of {len(intraday_stats)} total rows):")
        for col, count in columns_with_missing.items():
            pct = (count / len(intraday_stats)) * 100
            print(f"    {col:<40} {count:>4} missing ({pct:>5.1f}%)")

    # Drop columns that are missing for most rows (>90%) - these are features unavailable at this cutoff hour
    threshold = 0.9 * len(intraday_stats)
    columns_to_drop = [col for col, count in missing_counts.items() if count > threshold]

    if columns_to_drop:
        print(f"\n  Dropping {len(columns_to_drop)} columns with >90% missing data (unavailable at cutoff_hour={cutoff_hour}):")
        for col in columns_to_drop:
            print(f"    - {col}")
        intraday_stats = intraday_stats.drop(columns=columns_to_drop)

    # Now drop rows with any remaining missing data
    missing_mask = intraday_stats.isnull().any(axis=1)
    dropped_dates = intraday_stats[missing_mask]['date'].tolist()
    intraday_stats = intraday_stats.dropna()
    final_count = len(intraday_stats)

    print(f"\n  Dropped {len(dropped_dates)} days with incomplete data")

    # Log dropped dates and columns
    log_path = os.path.join(config.OUTPUT_DIR, 'dropped_dates.log')
    with open(log_path, 'w') as f:
        f.write(f"Data Filtering Report for cutoff_hour={cutoff_hour}\n")
        f.write("=" * 80 + "\n\n")

        if columns_to_drop:
            f.write(f"Dropped {len(columns_to_drop)} columns (>90% missing, unavailable at cutoff hour):\n")
            for col in sorted(columns_to_drop):
                f.write(f"  - {col}\n")
            f.write("\n")

        f.write(f"Dropped {len(dropped_dates)} dates due to incomplete data:\n\n")
        for date in sorted(dropped_dates):
            f.write(f"{date}\n")

    print(f"  ✓ Logged dropped dates to: {log_path}")

    # ================================================================
    # H. Save final feature set
    # ================================================================
    output_path = os.path.join(config.OUTPUT_DIR, 'intraday_stats.csv')
    intraday_stats.to_csv(output_path, index=False)

    print(f"\n  ✓ Saved to: {output_path}")
    print(f"  Total days: {final_count}")
    print(f"  Total features: {len(intraday_stats.columns) - 2}")  # Exclude date and target
    print(f"  Date range: {intraday_stats['date'].min()} to {intraday_stats['date'].max()}")

    # Print feature categories
    lag_features = [col for col in intraday_stats.columns if col.startswith('lag_')]
    forecast_features = [col for col in intraday_stats.columns if col.startswith('forecast_')]
    seasonal_features = ['day_of_year', 'month', 'day_of_week', 'day_of_year_sin',
                         'day_of_year_cos', 'month_sin', 'month_cos']

    print(f"\n  Feature breakdown:")
    print(f"    Intraday stats: ~32 features")
    print(f"    Lag features: {len(lag_features)}")
    print(f"    Forecast features: {len(forecast_features)}")
    print(f"    Seasonal features: {len([f for f in seasonal_features if f in intraday_stats.columns])}")

    return True


# ================================================================
# MAIN
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Collect 5-minute observation training data in modular steps"
    )
    parser.add_argument(
        '--cutoff_hour',
        type=int,
        default=config.DEFAULT_CUTOFF_HOUR,
        help=f'Hour of day to use as cutoff (default: {config.DEFAULT_CUTOFF_HOUR})'
    )
    parser.add_argument(
        '--step',
        type=int,
        choices=[1, 2, 3, 4, 5],
        help='Run only a specific step (default: run all steps)'
    )
    parser.add_argument(
        '--start_date',
        type=str,
        default=config.TRAINING_START_DATE,
        help=f'Start date YYYY-MM-DD (default: {config.TRAINING_START_DATE})'
    )
    parser.add_argument(
        '--end_date',
        type=str,
        default=config.TRAINING_END_DATE,
        help=f'End date YYYY-MM-DD (default: {config.TRAINING_END_DATE})'
    )

    args = parser.parse_args()

    print("=" * 80)
    print("5-MINUTE OBSERVATION TRAINING DATA COLLECTION")
    print(f"Date Range: {args.start_date} to {args.end_date}")
    print(f"Cutoff Hour: {args.cutoff_hour}:00 MST")
    print("=" * 80)

    # Create output directories
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Run steps
    if args.step is None:
        # Run all steps
        steps = [
            (1, lambda: step1_fetch_wethrnet_observations(args.start_date, args.end_date)),
            (2, step2_extract_daily_highs),
            (3, lambda: step3_fetch_openmeteo_forecasts(args.start_date, args.end_date)),
            (4, lambda: step4_interpolate_and_calculate_offsets(args.cutoff_hour)),
            (5, lambda: step5_calculate_features(args.cutoff_hour))
        ]
    else:
        # Run single step
        step_funcs = {
            1: lambda: step1_fetch_wethrnet_observations(args.start_date, args.end_date),
            2: step2_extract_daily_highs,
            3: lambda: step3_fetch_openmeteo_forecasts(args.start_date, args.end_date),
            4: lambda: step4_interpolate_and_calculate_offsets(args.cutoff_hour),
            5: lambda: step5_calculate_features(args.cutoff_hour)
        }
        steps = [(args.step, step_funcs[args.step])]

    # Execute steps
    for step_num, step_func in steps:
        success = step_func()
        if not success:
            print(f"\n✗ Step {step_num} failed. Aborting.")
            return

    print("\n" + "=" * 80)
    print("✓ DATA COLLECTION COMPLETE")
    print("=" * 80)
    print(f"\nNext step: Run train_5min_model.py to train the model")


if __name__ == "__main__":
    main()
