#!/usr/bin/env python3
"""Debug script to understand what's happening with predict_today.py"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, date

# Add paths
repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / 'ensemble'))

from predict_today import collect_todays_data

print("=" * 80)
print("DEBUGGING PREDICT_TODAY")
print("=" * 80)
print(f"\nCurrent time: {datetime.now()}")
print(f"Date.today(): {date.today()}")
print()

# Collect data
features_df, prediction_date = collect_todays_data()

print(f"\n🎯 Prediction date: {prediction_date}")

if features_df is not None and not features_df.empty:
    print("\n" + "=" * 80)
    print("FEATURES DATAFRAME ANALYSIS")
    print("=" * 80)

    print(f"\nShape: {features_df.shape}")
    print(f"Date column: {features_df['date'].values if 'date' in features_df.columns else 'NO DATE COLUMN'}")

    print(f"\n\nAll columns ({len(features_df.columns)}):")
    for col in sorted(features_df.columns):
        val = features_df[col].values[0]
        print(f"  {col:40s} = {val}")

    print("\n" + "=" * 80)
    print("CHECKING FOR NaN VALUES")
    print("=" * 80)

    null_cols = features_df.isnull().sum()
    null_cols = null_cols[null_cols > 0]

    if len(null_cols) > 0:
        print("\nColumns with NaN:")
        for col, count in null_cols.items():
            print(f"  {col}: {count} NaN values")
    else:
        print("\n✓ No NaN values in features_df")

    print("\n" + "=" * 80)
    print("TEMPERATURE SANITY CHECK")
    print("=" * 80)

    # Show morning temperature stats
    temp_cols = [c for c in features_df.columns if 'temp' in c.lower() or 'tmax' in c.lower() or 'tmin' in c.lower()]
    print("\nTemperature-related columns:")
    for col in temp_cols:
        val = features_df[col].values[0]
        print(f"  {col:40s} = {val:.1f}°F" if not pd.isna(val) else f"  {col:40s} = NaN")

    # Show forecast values
    forecast_cols = [c for c in features_df.columns if 'forecast' in c.lower()]
    print("\nForecast-related columns:")
    for col in forecast_cols:
        val = features_df[col].values[0]
        if pd.api.types.is_numeric_dtype(features_df[col]):
            print(f"  {col:40s} = {val:.1f}" if not pd.isna(val) else f"  {col:40s} = NaN")
        else:
            print(f"  {col:40s} = {val}")
else:
    print("\n❌ Failed to collect features_df")
