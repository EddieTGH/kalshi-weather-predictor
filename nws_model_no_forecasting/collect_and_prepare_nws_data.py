"""
Quick Start Script: Collect and Prepare NWS Time Series Data

This script:
1. Collects 3 years of KDEN time series data from IEM
2. Cleans the data (handles observation types)
3. Creates features for model training
4. Generates training-ready dataset

Features/Columns List:
date,temp_max_so_far,temp_min_morning,temp_mean_morning,temp_std_morning,num_obs_morning,temp_trend,dwpf_mean,dwpf_min,dwpf_max,sknt_mean,sknt_max,relh_mean,p01i_sum,day_of_year,month,day_of_week,day_of_year_sin,day_of_year_cos,month_sin,month_cos,tmax_lag_1d,tmax_lag_2d,tmax_lag_3d,TMAX

Usage:
    python collect_and_prepare_nws_data.py

Output:
    data/kden_timeseries_3yr.csv - Raw time series data
    data/nws_training_data.csv - Training-ready dataset with features
"""
import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from models.shared.iem_api import IEMDataAPI
from models.shared.timeseries_features import TimeSeriesFeatureEngineer


def main():
    print("=" * 80)
    print("NWS TIME SERIES DATA COLLECTION & PREPARATION")
    print("=" * 80)

    # Create data directory if needed
    os.makedirs('data', exist_ok=True)

    # ===================================================================
    # STEP 1: Collect Time Series Data from IEM
    # ===================================================================
    print("\n" + "=" * 80)
    print("STEP 1: Collecting KDEN Time Series Data from IEM")
    print("=" * 80)

    timeseries_file = 'data/kden_timeseries_25yr.csv'

    # Check if already collected
    if os.path.exists(timeseries_file):
        print(f"\n✓ Found existing file: {timeseries_file}")
        response = input("Do you want to re-download? (y/N): ")
        if response.lower() != 'y':
            print("Skipping download, using existing file.")
        else:
            print("\nDownloading data from IEM...")
            iem = IEMDataAPI(station_id="KDEN")
            df_timeseries = iem.fetch_multi_year(years=3, chunk_months=3)
            if df_timeseries is not None:
                df_timeseries.to_csv(timeseries_file, index=False)
                print(f"\n✓ Saved to: {timeseries_file}")
            else:
                print("\n✗ Failed to download data")
                return
    else:
        print("\nDownloading 25 years of data from IEM...")
        print("This may take 2-5 minutes...")
        iem = IEMDataAPI(station_id="KDEN")
        df_timeseries = iem.fetch_multi_year(years=25, chunk_months=3)
        if df_timeseries is not None:
            df_timeseries.to_csv(timeseries_file, index=False)
            print(f"\n✓ Saved to: {timeseries_file}")
        else:
            print("\n✗ Failed to download data")
            return

    # ===================================================================
    # STEP 2: Load and Prepare Data
    # ===================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Loading and Preparing Data")
    print("=" * 80)

    # Load time series data
    print("\nLoading time series data...")
    df_ts = pd.read_csv(timeseries_file)
    df_ts['valid'] = pd.to_datetime(df_ts['valid'])
    print(f"  Loaded {len(df_ts):,} observations")
    print(f"  Date range: {df_ts['valid'].min()} to {df_ts['valid'].max()}")

    # Identify observation types
    print("\nIdentifying observation types...")
    iem = IEMDataAPI()
    df_ts = iem.identify_observation_type(df_ts)

    hourly_count = (df_ts['obs_type'] == 'hourly').sum()
    fivemin_count = (df_ts['obs_type'] == '5-minute').sum()
    print(f"  Hourly observations: {hourly_count:,} ({100*hourly_count/len(df_ts):.1f}%)")
    print(f"  5-minute observations: {fivemin_count:,} ({100*fivemin_count/len(df_ts):.1f}%)")

    # Clean temperature data
    # IEM provides data in Fahrenheit (tmpf), so we use it directly
    print("\nPreparing temperature data...")
    df_ts['temp_f_cleaned'] = df_ts['tmpf']

    # Add date column
    df_ts['date'] = df_ts['valid'].dt.date

    print(f"  Temperature range: {df_ts['temp_f_cleaned'].min():.1f}°F to {df_ts['temp_f_cleaned'].max():.1f}°F")

    # ===================================================================
    # STEP 3: Load Daily Highs (Target Variable)
    # ===================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Loading Daily Highs (TMAX)")
    print("=" * 80)

    daily_file = 'data/raw_weather_data.csv'
    if not os.path.exists(daily_file):
        print(f"\n✗ Error: Daily data file not found: {daily_file}")
        print("Please run: python collect_data.py --years 30")
        return

    print(f"\nLoading daily highs from: {daily_file}")
    df_daily = pd.read_csv(daily_file)
    df_daily['date'] = pd.to_datetime(df_daily['date']).dt.date

    print(f"  Loaded {len(df_daily):,} days")
    print(f"  Date range: {df_daily['date'].min()} to {df_daily['date'].max()}")

    # ===================================================================
    # STEP 4: Create Features
    # ===================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Creating Features from Time Series")
    print("=" * 80)

    print("\nEngineering features...")
    print("  Using observations before 12:00 PM to predict daily high")

    fe = TimeSeriesFeatureEngineer(target_column='TMAX')

    features_df = fe.create_all_features(
        timeseries_df=df_ts,
        daily_df=df_daily,
        forecast_df=None,  # Can add forecasts later
        cutoff_hour=12  # Use observations before noon
    )

    print(f"\n  Created features for {len(features_df):,} days")
    print(f"  Features created: {len(features_df.columns)} columns")

    # ===================================================================
    # STEP 5: Merge with Target Variable
    # ===================================================================
    print("\n" + "=" * 80)
    print("STEP 5: Creating Training Dataset")
    print("=" * 80)

    # Merge features with actual daily highs
    features_df['date'] = pd.to_datetime(features_df['date'])
    df_daily['date'] = pd.to_datetime(df_daily['date'])

    training_data = features_df.merge(
        df_daily[['date', 'TMAX']],
        on='date',
        how='inner'
    )

    print(f"\nMerged dataset:")
    print(f"  Total days: {len(training_data):,}")

    # Check for missing values
    missing_counts = training_data.isnull().sum()
    cols_with_missing = missing_counts[missing_counts > 0]

    if len(cols_with_missing) > 0:
        print(f"\nColumns with missing values:")
        for col, count in cols_with_missing.items():
            print(f"  {col}: {count} ({100*count/len(training_data):.1f}%)")

        # Remove rows with missing target
        before_len = len(training_data)
        training_data = training_data[training_data['TMAX'].notna()].copy()
        after_len = len(training_data)
        if after_len < before_len:
            print(f"\nRemoved {before_len - after_len} rows with missing TMAX")
    else:
        print("\n✓ No missing values")

    # ===================================================================
    # STEP 6: Save Training Data
    # ===================================================================
    output_file = 'data/nws_training_data.csv'
    training_data.to_csv(output_file, index=False)

    print("\n" + "=" * 80)
    print("✓ TRAINING DATASET CREATED!")
    print("=" * 80)
    print(f"\nSaved to: {output_file}")
    print(f"Rows: {len(training_data):,}")
    print(f"Columns: {len(training_data.columns)}")

    print("\nSample features:")
    print(training_data.head())

    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\n1. Train the model:")
    print("   python train_nws_model.py")
    print("\n2. Make predictions:")
    print("   python predict_nws_model.py")
    print("\n3. Compare with partner's model:")
    print("   python compare_models.py --model outputs/nws_model.pkl")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
