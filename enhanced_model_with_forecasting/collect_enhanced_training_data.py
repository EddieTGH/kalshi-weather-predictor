"""
Enhanced Data Collection Script

Collects and prepares training data with:
1. NWS time series observations (temperature, wind, dewpoint, etc.)
2. Professional forecasts (OpenMeteo)
3. Weather variable features
4. Historical daily highs

Features/Columns List:
date,temp_max_so_far,temp_min_morning,temp_mean_morning,temp_std_morning,num_obs_morning,temp_trend,dwpf_mean,dwpf_min,dwpf_max,sknt_mean,sknt_max,relh_mean,p01i_sum,day_of_year,month,day_of_week,day_of_year_sin,day_of_year_cos,month_sin,month_cos,forecast_high,forecast_low,forecast_precip,forecast_wind,tmax_lag_1d,tmax_lag_2d,tmax_lag_3d,TMAX

Usage:
    python collect_enhanced_training_data.py --cutoff_hour 12
    python collect_enhanced_training_data.py --cutoff_hour 10
    python collect_enhanced_training_data.py --cutoff_hour 14

Output:
    data/cutoff_XXhr/enhanced_training_data_cutoff_XXhr.csv - Complete training dataset
"""
import pandas as pd
import os
import sys
import argparse
from datetime import datetime

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from models.shared.iem_api import IEMDataAPI
from models.shared.timeseries_features import TimeSeriesFeatureEngineer
from enhanced_model_with_forecasting.enhanced_forecast_collector import DailyForecastCollector


def main(cutoff_hour=12):
    """
    Collect enhanced training data with specified cutoff hour.

    Args:
        cutoff_hour (int): Hour of day (0-23) to use as cutoff for predictions.
                          Default is 12 (noon Mountain Time).
    """
    GFS_ONLY = True
    if GFS_ONLY:
        print("=" * 80)
        print("Running with GFS only, 8 years of data, no ensemble")
        print("=" * 80)

    print("=" * 80)
    print("ENHANCED NWS DATA COLLECTION WITH FORECASTS & WEATHER VARIABLES")
    print(f"Cutoff Hour: {cutoff_hour}:00 Mountain Time")
    print("=" * 80)

    # Create data directory with cutoff hour subfolder
    output_dir = f'data/cutoff_{cutoff_hour:02d}hr'
    os.makedirs(output_dir, exist_ok=True)

    # ================================================================
    # STEP 1: Load Time Series Data (Already Collected)
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 1: Loading NWS Time Series Data")
    print("=" * 80)

    timeseries_file = 'data/kden_timeseries_25yr.csv'

    if not os.path.exists(timeseries_file):
        print(f"\n✗ Error: Time series data not found: {timeseries_file}")
        print("Please run: python collect_and_prepare_nws_data.py")
        return

    print(f"\nLoading: {timeseries_file}")
    df_ts = pd.read_csv(timeseries_file)
    df_ts['valid'] = pd.to_datetime(df_ts['valid'])

    print(f"  Loaded {len(df_ts):,} observations")
    print(f"  Date range: {df_ts['valid'].min()} to {df_ts['valid'].max()}")

    # Check what weather variables we have
    weather_vars = ['tmpf', 'dwpf', 'sknt', 'relh', 'p01i', 'drct']
    available_vars = [v for v in weather_vars if v in df_ts.columns]

    print(f"\n  Available weather variables: {len(available_vars)}/{len(weather_vars)}")
    for var in available_vars:
        non_null = df_ts[var].notna().sum()
        print(f"    {var}: {non_null:,} observations ({100*non_null/len(df_ts):.1f}%)")

    # Prepare temperature data
    df_ts['temp_f_cleaned'] = df_ts['tmpf']
    df_ts['date'] = df_ts['valid'].dt.date

    # ================================================================
    # STEP 2: Collect Forecast Data
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Collecting Forecast Data (OpenMeteo)")
    print("=" * 80)

    forecast_file = 'data/forecast_history_8years.csv'

    # Check if already collected
    if os.path.exists(forecast_file):
        print(f"\n✓ Found existing forecast file: {forecast_file}")
        response = input("Do you want to re-download forecasts? (y/N): ")
        if response.lower() != 'y':
            print("Using existing forecast data.")
            df_forecast = pd.read_csv(forecast_file)
            df_forecast['date'] = pd.to_datetime(df_forecast['date']).dt.date
        else:
            df_forecast = collect_forecasts(df_ts, forecast_file)
    else:
        df_forecast = collect_forecasts(df_ts, forecast_file)

    if df_forecast is None or df_forecast.empty:
        print("\n⚠ Warning: No forecast data available")
        print("Continuing without forecasts (model will be less accurate)")
        df_forecast = None
    else:
        print(f"\n✓ Forecast data ready: {len(df_forecast):,} days")

    # ================================================================
    # STEP 3: Load Daily Highs
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Loading Daily Highs (Target Variable)")
    print("=" * 80)

    daily_file = 'data/raw_weather_data.csv'
    if not os.path.exists(daily_file):
        print(f"\n✗ Error: Daily data not found: {daily_file}")
        print("Please run: python collect_data.py --years 30")
        return

    print(f"\nLoading: {daily_file}")
    df_daily = pd.read_csv(daily_file)
    df_daily['date'] = pd.to_datetime(df_daily['date']).dt.date

    print(f"  Loaded {len(df_daily):,} days")

    # ================================================================
    # STEP 4: Create Enhanced Features
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Creating Enhanced Features")
    print("=" * 80)

    print("\nFeature engineering...")
    print(f"  ✓ Using cutoff hour: {cutoff_hour}:00 Mountain Time")
    print("  ✓ Temperature stats (max_so_far, trend, etc.)")
    print("  ✓ Weather variables (wind, dewpoint, humidity)")

    if df_forecast is not None:
        print("  ✓ Professional forecasts (OpenMeteo)")

    print("  ✓ Lag features (yesterday's high, etc.)")
    print("  ✓ Seasonal features")

    fe = TimeSeriesFeatureEngineer(target_column='TMAX')

    features_df = fe.create_all_features(
        timeseries_df=df_ts,
        daily_df=df_daily,
        forecast_df=df_forecast,
        cutoff_hour=cutoff_hour
    )

    print(f"\n  Created features for {len(features_df):,} days")
    print(f"  Total features: {len(features_df.columns)} columns")

    # ================================================================
    # STEP 5: Create Training Dataset
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 5: Creating Training Dataset")
    print("=" * 80)

    # Merge with actual daily highs
    features_df['date'] = pd.to_datetime(features_df['date'])
    df_daily['date'] = pd.to_datetime(df_daily['date'])

    training_data = features_df.merge(
        df_daily[['date', 'TMAX']],
        on='date',
        how='inner'
    )

    print(f"\nMerged dataset: {len(training_data):,} days")

    # TRIM data based on GFS_ONLY setting
    if GFS_ONLY:
        print("\n" + "=" * 80)
        print("GFS_ONLY MODE: Cleaning Data")
        print("=" * 80)

        # Count rows before trimming
        rows_before = len(training_data)

        # STEP 1: Remove rows without GFS forecast or TMAX
        print("\n1. Removing rows without GFS forecast or TMAX...")

        # Check if GFS forecast column exists
        gfs_high_col = 'forecast_gfs_seamless_high'
        if gfs_high_col in training_data.columns:
            # Keep only rows with both GFS forecast and TMAX
            training_data = training_data[
                training_data[gfs_high_col].notna() &
                training_data['TMAX'].notna()
            ].copy()
            rows_after_trim = len(training_data)
            removed_rows = rows_before - rows_after_trim
            print(f"   ✓ Removed {removed_rows:,} rows without GFS forecast or TMAX")
            print(f"   ✓ Remaining: {rows_after_trim:,} days")
        else:
            print(f"   ⚠ Warning: {gfs_high_col} column not found!")

        # STEP 2: Drop ICON, GEM, and ensemble columns
        print("\n2. Removing ICON, GEM, and ensemble columns...")

        # Find columns to drop
        cols_to_drop = [col for col in training_data.columns if any([
            'icon_seamless' in col.lower(),
            'gem_seamless' in col.lower(),
            'ensemble' in col.lower(),
            'forecast_gfs_seamless_precip_prob' in col.lower(),
        ])]

        if cols_to_drop:
            print(f"   Dropping {len(cols_to_drop)} columns:")
            for col in cols_to_drop:
                print(f"     - {col}")
            training_data = training_data.drop(columns=cols_to_drop)
            print(f"   ✓ Removed {len(cols_to_drop)} ensemble-related columns")
        else:
            print(f"   ✓ No ICON/GEM/ensemble columns found (already clean)")

        print(f"\n✓ Final dataset: {len(training_data):,} days with {len(training_data.columns)} features")
        print("=" * 80)

    # Check for missing values
    missing_counts = training_data.isnull().sum()
    cols_with_missing = missing_counts[missing_counts > 0]

    if len(cols_with_missing) > 0:
        print(f"\nColumns with missing values:")
        for col, count in cols_with_missing.items():
            pct = 100 * count / len(training_data)
            if pct > 50:
                print(f"  {col}: {count} ({pct:.1f}%) ⚠")
            else:
                print(f"  {col}: {count} ({pct:.1f}%)")

    # ================================================================
    # STEP 6: Save Enhanced Training Data
    # ================================================================
    output_file = f'{output_dir}/enhanced_training_data_cutoff_{cutoff_hour:02d}hr.csv'
    training_data.to_csv(output_file, index=False)

    print("\n" + "=" * 80)
    print("✓ ENHANCED TRAINING DATASET CREATED!")
    print("=" * 80)
    print(f"\nSaved to: {output_file}")
    print(f"Rows: {len(training_data):,}")
    print(f"Columns: {len(training_data.columns)}")

    # Show feature summary
    print("\n" + "=" * 80)
    print("FEATURE SUMMARY")
    print("=" * 80)

    # Categorize features
    temp_features = [c for c in training_data.columns if 'temp' in c.lower()]
    weather_features = [c for c in training_data.columns if any(x in c for x in ['dwpf', 'sknt', 'relh', 'p01i'])]
    forecast_features = [c for c in training_data.columns if 'forecast' in c.lower()]
    lag_features = [c for c in training_data.columns if 'lag' in c]
    seasonal_features = [c for c in training_data.columns if any(x in c for x in ['day_of_year', 'month'])]

    print(f"\nTemperature features: {len(temp_features)}")
    for f in temp_features[:5]:
        print(f"  - {f}")

    if weather_features:
        print(f"\nWeather variable features: {len(weather_features)}")
        for f in weather_features:
            print(f"  - {f}")

    if forecast_features:
        print(f"\nForecast features: {len(forecast_features)}")
        for f in forecast_features:
            print(f"  - {f}")

    print(f"\nLag features: {len(lag_features)}")
    for f in lag_features:
        print(f"  - {f}")

    print(f"\nSeasonal features: {len(seasonal_features)}")

    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\n1. Train enhanced model:")
    print("   python train_nws_model.py")
    print("   (Update script to use 'enhanced_training_data.csv')")
    print("\n2. Expected improvement:")
    print("   Current MAE: 2.65°F")
    print("   With forecasts: ~1.5-2.0°F")
    print("   With weather vars: ~1.8-2.3°F")
    print("   With both: ~1.3-1.8°F 🎯")
    print("\n" + "=" * 80)


def collect_forecasts(df_ts, forecast_file):
    """Collect historical forecasts from OpenMeteo."""
    print("\nDownloading forecasts from OpenMeteo...")
    print("This may take 2-3 minutes...")

    # Get date range from time series data
    # Min allowed for GFS forecasting is 2018
    orig_start_date = df_ts['valid'].min().date()
    min_allowed_date = pd.to_datetime("2018-01-01").date()
    if orig_start_date < min_allowed_date:
        start_date = min_allowed_date
    else:
        start_date = orig_start_date
    end_date = df_ts['valid'].max().date()

    print(f"  Period: {start_date} to {end_date}")

    collector = DailyForecastCollector()

    df_forecast = collector.collect_historical_forecasts(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d"),
        gfs_only=True
    )

    if df_forecast is not None:
        df_forecast.to_csv(forecast_file, index=False)
        print(f"\n✓ Saved forecasts to: {forecast_file}")

    return df_forecast


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Collect enhanced training data with configurable cutoff hour',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python collect_enhanced_training_data.py --cutoff_hour 12
  python collect_enhanced_training_data.py --cutoff_hour 10
  python collect_enhanced_training_data.py --cutoff_hour 14

Output:
  data/cutoff_XXhr/enhanced_training_data_cutoff_XXhr.csv
        """
    )
    parser.add_argument(
        '--cutoff_hour',
        type=int,
        default=12,
        choices=range(0, 24),
        metavar='HOUR',
        help='Hour of day (0-23) to use as cutoff for predictions. Default: 12 (noon Mountain Time)'
    )

    args = parser.parse_args()

    try:
        main(cutoff_hour=args.cutoff_hour)
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
