"""
Script to verify that the maximum temperature observed in 5-minute data
matches the daily TMAX recorded in raw_weather_data.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# File paths
TIMESERIES_FILE = Path(__file__).parent.parent / "enhanced_model_with_forecasting/data/kden_timeseries_25yr.csv"
DAILY_FILE = Path(__file__).parent.parent / "data/raw_weather_data.csv"

def main():
    print("Loading 5-minute timeseries data...")
    # Read 5-minute data
    df_5min = pd.read_csv(TIMESERIES_FILE)
    df_5min['valid'] = pd.to_datetime(df_5min['valid'])
    df_5min['date'] = df_5min['valid'].dt.date

    print(f"Loaded {len(df_5min):,} 5-minute observations")
    print(f"Date range: {df_5min['date'].min()} to {df_5min['date'].max()}")

    print("\nCalculating daily max from 5-minute data...")
    # Count observations per day and calculate daily maximum
    daily_stats = df_5min.groupby('date').agg({
        'tmpf': ['max', 'count']
    }).reset_index()
    daily_stats.columns = ['date', 'max_tmpf_5min', 'obs_count']
    daily_stats['date'] = pd.to_datetime(daily_stats['date'])

    print(f"Total days in 5-minute data: {len(daily_stats):,}")
    print(f"Days with < 280 observations: {(daily_stats['obs_count'] < 280).sum():,}")
    print(f"Days with >= 280 observations: {(daily_stats['obs_count'] >= 280).sum():,}")

    # Filter to only days with at least 280 observations (out of 288 possible)
    daily_max_from_5min = daily_stats[daily_stats['obs_count'] >= 280].copy()
    print(f"\nUsing only days with >= 280 observations: {len(daily_max_from_5min):,} days")

    print(f"Calculated daily max for {len(daily_max_from_5min):,} days")

    print("\nLoading daily weather data...")
    # Read daily data
    df_daily = pd.read_csv(DAILY_FILE)
    df_daily['date'] = pd.to_datetime(df_daily['date'])

    print(f"Loaded {len(df_daily):,} daily records")
    print(f"Date range: {df_daily['date'].min().date()} to {df_daily['date'].max().date()}")

    # Merge the two datasets
    print("\nMerging datasets...")
    merged = pd.merge(
        daily_max_from_5min,
        df_daily[['date', 'TMAX']],
        on='date',
        how='inner'
    )

    print(f"Found {len(merged):,} overlapping days")

    # Compare temperatures
    # Handle potential NaN values
    merged_clean = merged.dropna(subset=['max_tmpf_5min', 'TMAX'])

    print(f"\nComparing {len(merged_clean):,} days with complete data...")

    # Check if temperatures match (allowing for small floating point differences)
    merged_clean['difference'] = merged_clean['max_tmpf_5min'] - merged_clean['TMAX']
    merged_clean['match'] = np.abs(merged_clean['difference']) < 0.01

    # Summary statistics
    num_matches = merged_clean['match'].sum()
    num_total = len(merged_clean)
    match_pct = (num_matches / num_total * 100) if num_total > 0 else 0

    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"Total days compared: {num_total:,}")
    print(f"Matching days: {num_matches:,} ({match_pct:.2f}%)")
    print(f"Non-matching days: {num_total - num_matches:,} ({100-match_pct:.2f}%)")

    if num_total > 0:
        print(f"\nDifference statistics:")
        print(f"  Mean difference: {merged_clean['difference'].mean():.2f}°F")
        print(f"  Std deviation: {merged_clean['difference'].std():.2f}°F")
        print(f"  Min difference: {merged_clean['difference'].min():.2f}°F")
        print(f"  Max difference: {merged_clean['difference'].max():.2f}°F")

    # Show some examples of non-matching days
    non_matching = merged_clean[~merged_clean['match']].copy()

    if len(non_matching) > 0:
        print("\n" + "="*70)
        print(f"SAMPLE OF NON-MATCHING DAYS (showing up to 20):")
        print("="*70)
        non_matching_sorted = non_matching.sort_values('difference', key=abs, ascending=False)
        display_cols = ['date', 'max_tmpf_5min', 'TMAX', 'difference']
        print(non_matching_sorted[display_cols].head(20).to_string(index=False))

        # Check if 5-minute data consistently higher or lower
        higher_count = (merged_clean['difference'] > 0.01).sum()
        lower_count = (merged_clean['difference'] < -0.01).sum()

        print(f"\nDays where 5-min max > daily TMAX: {higher_count:,}")
        print(f"Days where 5-min max < daily TMAX: {lower_count:,}")
    else:
        print("\n✓ All temperatures match perfectly!")

    print("\n" + "="*70)

if __name__ == "__main__":
    main()
