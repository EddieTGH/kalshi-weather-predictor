"""
Fetch All Available NWS Observations for KDEN

Fetches up to 400 recent observations from the National Weather Service API
and exports them to CSV with date, time, temperature (F and C).

Usage:
    python fetch_nws_observations.py
    python fetch_nws_observations.py --limit 500
    python fetch_nws_observations.py --output my_observations.csv
"""
import pandas as pd
import argparse
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, parent_dir)

from models.shared.iem_api import IEMDataAPI


def main():
    parser = argparse.ArgumentParser(
        description="Fetch all available NWS observations for KDEN"
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=400,
        help='Maximum number of observations to fetch (default: 400)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='nws_all_observations.csv',
        help='Output CSV file name (default: nws_all_observations.csv)'
    )
    parser.add_argument(
        '--station',
        type=str,
        default='KDEN',
        help='Station ID (default: KDEN for Denver)'
    )

    args = parser.parse_args()

    print("=" * 80)
    print("NWS OBSERVATIONS FETCHER")
    print("=" * 80)
    print(f"\nStation: {args.station}")
    print(f"Limit: {args.limit} observations")
    print(f"Output: {args.output}")
    print()

    # Initialize API client
    iem = IEMDataAPI(station_id=args.station)

    # Fetch all available observations (no time filter)
    print("Fetching observations from NWS API...")
    df = iem.fetch_nws_observations(limit=args.limit)

    if df is None or df.empty:
        print("\n✗ Error: No observations retrieved")
        return

    # Prepare export data
    export_df = df.copy()
    export_df['date'] = export_df['valid'].dt.date
    export_df['time'] = export_df['valid'].dt.time
    export_df['temperature_f'] = export_df['tmpf']
    export_df['temperature_c'] = (export_df['tmpf'] - 32) * 5/9

    # Select columns
    export_cols = ['date', 'time', 'temperature_f', 'temperature_c']
    export_df = export_df[export_cols]

    # Save to CSV
    export_df.to_csv(args.output, index=False)

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\n✓ Retrieved {len(df)} observations")
    print(f"\nTime range:")
    print(f"  First: {df['valid'].min()}")
    print(f"  Last:  {df['valid'].max()}")

    # Calculate time span
    time_span = df['valid'].max() - df['valid'].min()
    hours = time_span.total_seconds() / 3600
    print(f"  Span:  {hours:.1f} hours")

    print(f"\nTemperature:")
    temp_data = df['tmpf'].dropna()
    if not temp_data.empty:
        print(f"  Min:  {temp_data.min():.1f}°F ({(temp_data.min() - 32) * 5/9:.1f}°C)")
        print(f"  Max:  {temp_data.max():.1f}°F ({(temp_data.max() - 32) * 5/9:.1f}°C)")
        print(f"  Mean: {temp_data.mean():.1f}°F ({(temp_data.mean() - 32) * 5/9:.1f}°C)")
        print(f"  Values available: {len(temp_data)} / {len(df)} ({100*len(temp_data)/len(df):.1f}%)")

    # Count observations per date
    obs_per_date = export_df.groupby('date').size()
    print(f"\nObservations per date:")
    for date, count in obs_per_date.items():
        print(f"  {date}: {count} observations")

    print(f"\n✓ Exported to: {args.output}")

    # Show first and last 10 rows
    print("\n" + "=" * 80)
    print("FIRST 10 OBSERVATIONS")
    print("=" * 80)
    print(export_df.head(10).to_string(index=False))

    print("\n" + "=" * 80)
    print("LAST 10 OBSERVATIONS")
    print("=" * 80)
    print(export_df.tail(10).to_string(index=False))

    print("\n" + "=" * 80)
    print("✓ COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
