"""
Aggregate NWS Observations to Running CSV File

Fetches new NWS observations and appends them to an existing CSV file,
removing duplicates to maintain a running log of all observations.

Usage:
    python aggregate_nws_observations.py
    python aggregate_nws_observations.py --file my_observations.csv
    python aggregate_nws_observations.py --limit 500
"""
import pandas as pd
import argparse
import sys
import os
from datetime import datetime

# Add project root directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)  # Go up one level from additional_scripts
sys.path.insert(0, project_root)

from models.shared.iem_api import IEMDataAPI


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate new NWS observations to running CSV file"
    )
    parser.add_argument(
        '--file',
        type=str,
        default='nws_all_observations.csv',
        help='CSV file to append to (default: nws_all_observations.csv)'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=400,
        help='Maximum number of new observations to fetch (default: 400)'
    )
    parser.add_argument(
        '--station',
        type=str,
        default='KDEN',
        help='Station ID (default: KDEN for Denver)'
    )

    args = parser.parse_args()

    print("=" * 80)
    print("NWS OBSERVATIONS AGGREGATOR")
    print("=" * 80)
    print(f"\nStation: {args.station}")
    print(f"File: {args.file}")
    print(f"Fetch limit: {args.limit} observations")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Check if file exists
    file_exists = os.path.exists(args.file)

    if file_exists:
        print(f"📁 Found existing file: {args.file}")
        df_existing = pd.read_csv(args.file)
        # Convert date column to date type for proper comparison
        df_existing['date'] = pd.to_datetime(df_existing['date']).dt.date
        print(f"   Existing observations: {len(df_existing)}")
        if not df_existing.empty:
            print(f"   Date range: {df_existing['date'].min()} to {df_existing['date'].max()}")
            print(f"   Latest observation: {df_existing['date'].iloc[-1]} {df_existing['time'].iloc[-1]}")
    else:
        print(f"📁 File not found. Will create new file: {args.file}")
        df_existing = pd.DataFrame(columns=['date', 'time', 'temperature_f', 'temperature_c'])

    # Initialize API client
    iem = IEMDataAPI(station_id=args.station)

    # Fetch new observations
    print(f"\n{'='*80}")
    print("FETCHING NEW OBSERVATIONS")
    print(f"{'='*80}\n")

    df_new = iem.fetch_nws_observations(limit=args.limit)

    if df_new is None or df_new.empty:
        print("\n✗ Error: No new observations retrieved")
        return

    # Prepare new data
    df_new_export = df_new.copy()
    df_new_export['date'] = df_new_export['valid'].dt.date
    df_new_export['time'] = df_new_export['valid'].dt.time
    df_new_export['temperature_f'] = df_new_export['tmpf']
    df_new_export['temperature_c'] = (df_new_export['tmpf'] - 32) * 5/9

    # Select columns
    export_cols = ['date', 'time', 'temperature_f', 'temperature_c']
    df_new_export = df_new_export[export_cols]

    print(f"\n✓ Fetched {len(df_new_export)} new observations")
    print(f"  Time range: {df_new_export['date'].min()} {df_new_export['time'].min()}")
    print(f"              to {df_new_export['date'].max()} {df_new_export['time'].max()}")

    # Combine existing and new data
    print(f"\n{'='*80}")
    print("AGGREGATING DATA")
    print(f"{'='*80}\n")

    if df_existing.empty:
        df_combined = df_new_export
        new_count = len(df_combined)
        duplicate_count = 0
    else:
        # Combine dataframes
        df_combined = pd.concat([df_existing, df_new_export], ignore_index=True)

        # Count before deduplication
        before_count = len(df_combined)

        # Create a datetime column for proper comparison
        df_combined['datetime'] = pd.to_datetime(
            df_combined['date'].astype(str) + ' ' + df_combined['time'].astype(str)
        )

        # Remove duplicates based on datetime
        df_combined = df_combined.drop_duplicates(subset=['datetime'], keep='first')

        # Sort by datetime
        df_combined = df_combined.sort_values('datetime').reset_index(drop=True)

        # Extract date and time back from datetime
        df_combined['date'] = df_combined['datetime'].dt.date
        df_combined['time'] = df_combined['datetime'].dt.time

        # Drop the temporary datetime column
        df_combined = df_combined.drop(columns=['datetime'])

        # Calculate new vs duplicate
        after_count = len(df_combined)
        new_count = after_count - len(df_existing)
        duplicate_count = before_count - after_count

    print(f"Previous total: {len(df_existing)}")
    print(f"Fetched: {len(df_new_export)}")
    print(f"Duplicates removed: {duplicate_count}")
    print(f"New observations added: {new_count}")
    print(f"New total: {len(df_combined)}")

    # Save to file
    df_combined.to_csv(args.file, index=False)
    print(f"\n✓ Saved to: {args.file}")

    # Summary statistics
    print(f"\n{'='*80}")
    print("UPDATED FILE SUMMARY")
    print(f"{'='*80}\n")

    print(f"Total observations: {len(df_combined)}")
    print(f"\nDate range:")
    print(f"  First: {df_combined['date'].min()} {df_combined['time'].iloc[0]}")
    print(f"  Last:  {df_combined['date'].max()} {df_combined['time'].iloc[-1]}")

    # Calculate time span
    first_dt = pd.to_datetime(str(df_combined['date'].min()) + ' ' + str(df_combined['time'].iloc[0]))
    last_dt = pd.to_datetime(str(df_combined['date'].max()) + ' ' + str(df_combined['time'].iloc[-1]))
    time_span = last_dt - first_dt
    hours = time_span.total_seconds() / 3600
    days = hours / 24
    print(f"  Span:  {days:.1f} days ({hours:.1f} hours)")

    # Observations per date
    obs_per_date = df_combined.groupby('date').size()
    print(f"\nObservations per date:")
    # Show last 10 dates
    for date, count in obs_per_date.tail(10).items():
        print(f"  {date}: {count} observations")

    if len(obs_per_date) > 10:
        print(f"  ... ({len(obs_per_date) - 10} earlier dates)")

    # Temperature stats for all data
    print(f"\nTemperature (all time):")
    temp_data = df_combined['temperature_f'].dropna()
    if not temp_data.empty:
        print(f"  Min:  {temp_data.min():.1f}°F ({(temp_data.min() - 32) * 5/9:.1f}°C)")
        print(f"  Max:  {temp_data.max():.1f}°F ({(temp_data.max() - 32) * 5/9:.1f}°C)")

    # Show what was newly added (if any)
    if new_count > 0:
        print(f"\n{'='*80}")
        print(f"NEWLY ADDED OBSERVATIONS ({new_count} total)")
        print(f"{'='*80}\n")

        # Get the newly added rows (last new_count rows after sorting)
        # This is approximate but good enough for display
        newly_added = df_combined.tail(min(new_count, 10))

        print("Last 10 newly added observations:")
        print(newly_added.to_string(index=False))
    else:
        print(f"\n⚠ No new observations were added (all were duplicates)")

    print(f"\n{'='*80}")
    print("✓ AGGREGATION COMPLETE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
