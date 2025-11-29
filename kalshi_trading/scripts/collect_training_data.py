#!/usr/bin/env python3
"""
Collect historical training data from Kalshi markets.

This script:
1. Connects to Kalshi API
2. Fetches historical market data
3. Matches with actual temperature outcomes
4. Generates labeled training examples
5. Saves to CSV for model training

Usage:
    python collect_training_data.py

    # Or with environment variables
    export KALSHI_EMAIL="your@email.com"
    export KALSHI_PASSWORD="your_password"
    python collect_training_data.py
"""

import os
import sys
from datetime import datetime, timedelta
from getpass import getpass
from pathlib import Path

# Add parent directory to path for imports
script_dir = Path(__file__).parent
parent_dir = script_dir.parent
sys.path.insert(0, str(parent_dir))

from data import KalshiAPI, HistoricalDataCollector


def get_credentials():
    """Get Kalshi credentials from environment or user input."""
    email = os.getenv('KALSHI_EMAIL')
    password = os.getenv('KALSHI_PASSWORD')

    if not email:
        print("\nKalshi API Credentials")
        print("=" * 80)
        email = input("Email: ")
    else:
        print(f"\nUsing email from environment: {email}")

    if not password:
        password = getpass("Password: ")
    else:
        print("Using password from environment")

    return email, password


def main():
    print("\n" + "=" * 80)
    print("KALSHI HISTORICAL DATA COLLECTION")
    print("=" * 80)

    # Get credentials
    try:
        email, password = get_credentials()
    except KeyboardInterrupt:
        print("\n\n❌ Cancelled by user")
        sys.exit(0)

    # Configuration
    location = 'KDEN'
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90)  # Last 90 days

    print(f"\nConfiguration:")
    print(f"  Location:   {location}")
    print(f"  Date range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    print(f"  Duration:   90 days")

    # Connect to API
    print("\n" + "=" * 80)
    print("STEP 1: Connecting to Kalshi API")
    print("=" * 80)

    try:
        api = KalshiAPI(email=email, password=password, demo=False)
        print("✓ Connected successfully!")
    except Exception as e:
        print(f"\n❌ Failed to connect: {e}")
        print("\nTroubleshooting:")
        print("  - Check your email and password")
        print("  - Make sure you have an active Kalshi account")
        print("  - Try the demo mode first: KalshiAPI(demo=True)")
        sys.exit(1)

    # Create collector
    print("\n" + "=" * 80)
    print("STEP 2: Setting up data collector")
    print("=" * 80)

    # Check for ensemble model
    ensemble_path = 'ensemble/best_ensemble.pkl'
    if os.path.exists(ensemble_path):
        print(f"✓ Found ensemble model: {ensemble_path}")
        collector = HistoricalDataCollector(
            kalshi_api=api,
            ensemble_model_path=ensemble_path
        )
    else:
        print(f"⚠ Ensemble model not found at {ensemble_path}")
        print("  Proceeding without ensemble features")
        collector = HistoricalDataCollector(kalshi_api=api)

    # Collect data
    print("\n" + "=" * 80)
    print("STEP 3: Collecting historical data")
    print("=" * 80)
    print("\nThis may take several minutes...")
    print("(Kalshi API has rate limits, so we fetch data gradually)\n")

    try:
        training_data = collector.collect_complete_training_data(
            location=location,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d'),
            save=True
        )

        if len(training_data) > 0:
            print("\n" + "=" * 80)
            print("✅ DATA COLLECTION COMPLETE!")
            print("=" * 80)

            print(f"\nCollected {len(training_data)} training examples")
            print(f"\nData saved to: kalshi_trading/data/historical/")

            # Show statistics
            print("\nDataset Statistics:")
            print(f"  Positive examples (should trade): {training_data['should_trade'].sum()}")
            print(f"  Negative examples (skip):         {(~training_data['should_trade'].astype(bool)).sum()}")

            if 'profit_if_bought_yes' in training_data.columns:
                print(f"\nProfit Statistics:")
                print(f"  Mean profit:   ${training_data['profit_if_bought_yes'].mean():.3f}")
                print(f"  Median profit: ${training_data['profit_if_bought_yes'].median():.3f}")
                print(f"  Max profit:    ${training_data['profit_if_bought_yes'].max():.3f}")
                print(f"  Min profit:    ${training_data['profit_if_bought_yes'].min():.3f}")

            # Show market type distribution
            if 'market_type' in training_data.columns:
                print(f"\nMarket Type Distribution:")
                for market_type, count in training_data['market_type'].value_counts().items():
                    print(f"  {market_type:12}: {count:4} examples")

            # Show sample
            print(f"\nSample (first 5 rows):")
            cols_to_show = ['date', 'market_type', 'threshold_lower', 'threshold_upper',
                           'yes_price', 'actual_temp', 'profit_if_bought_yes', 'should_trade']
            cols_available = [c for c in cols_to_show if c in training_data.columns]
            print(training_data[cols_available].head().to_string())

            print("\n" + "=" * 80)
            print("Next Steps:")
            print("=" * 80)
            print("\n1. Review the collected data")
            print("2. Build FeatureBuilder to add ensemble and derived features")
            print("3. Train the decision model")
            print("4. Backtest on historical data")
            print("\n")

        else:
            print("\n⚠ No data collected")
            print("\nPossible reasons:")
            print("  - No closed markets in date range")
            print("  - API access issues")
            print("  - No matching weather data")

    except KeyboardInterrupt:
        print("\n\n❌ Collection interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error during collection: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
