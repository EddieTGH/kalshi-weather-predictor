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
    python collect_enhanced_training_data.py

Output:
    data/enhanced_training_data.csv - Complete training dataset
"""
import pandas as pd
import os
import sys
from datetime import datetime

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from models.shared.iem_api import IEMDataAPI
from models.shared.timeseries_features import TimeSeriesFeatureEngineer
from enhanced_model_with_forecasting.enhanced_forecast_collector import DailyForecastCollector


def main():
    print("=" * 80)
    print("ENHANCED NWS DATA COLLECTION WITH FORECASTS & WEATHER VARIABLES")
    print("=" * 80)

    # Create data directory
    os.makedirs('data', exist_ok=True)

    # ================================================================
    # STEP 1: Load Time Series Data (Already Collected)
    # ================================================================
    print("\n" + "=" * 80)
    print("STEP 1: Loading NWS Time Series Data")
    print("=" * 80)

    timeseries_file = 'data/kden_timeseries_3yr.csv'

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

    forecast_file = 'data/forecast_history.csv'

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
        cutoff_hour=12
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
    output_file = 'data/enhanced_training_data.csv'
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
    start_date = df_ts['valid'].min().date()
    end_date = df_ts['valid'].max().date()

    print(f"  Period: {start_date} to {end_date}")

    collector = DailyForecastCollector()

    df_forecast = collector.collect_historical_forecasts(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d")
    )

    if df_forecast is not None:
        df_forecast.to_csv(forecast_file, index=False)
        print(f"\n✓ Saved forecasts to: {forecast_file}")

    return df_forecast


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
