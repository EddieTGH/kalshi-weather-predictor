"""
Historical data collector for training the decision model.

Collects and merges three data sources:
1. Kalshi market data (prices, volume, spreads)
2. Ensemble predictions (μ, σ, probabilities)
3. Actual outcomes (observed temperatures)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pickle
import os
from pathlib import Path

from .kalshi_api import KalshiAPI


class HistoricalDataCollector:
    """
    Collects historical training data by merging:
    - Kalshi market snapshots
    - Ensemble predictions
    - Actual weather outcomes
    """

    def __init__(
        self,
        kalshi_api: KalshiAPI,
        ensemble_model_path: str = None,
        data_dir: str = 'kalshi_trading/data/historical'
    ):
        """
        Initialize historical data collector.

        Args:
            kalshi_api: Initialized Kalshi API client
            ensemble_model_path: Path to ensemble model (optional)
            data_dir: Directory to store collected data
        """
        self.api = kalshi_api
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Load ensemble model if provided
        self.ensemble = None
        if ensemble_model_path and os.path.exists(ensemble_model_path):
            with open(ensemble_model_path, 'rb') as f:
                self.ensemble = pickle.load(f)
            print(f"✓ Loaded ensemble model from {ensemble_model_path}")

    def collect_historical_markets(
        self,
        location: str = 'KDEN',
        start_date: str = None,
        end_date: str = None,
        save: bool = True
    ) -> pd.DataFrame:
        """
        Collect historical market data.

        Args:
            location: Airport code
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            save: Save to CSV

        Returns:
            DataFrame with columns:
            - date: Market settlement date
            - ticker: Market ticker
            - market_type: range/upper_tail/lower_tail
            - threshold_lower: Lower threshold
            - threshold_upper: Upper threshold
            - timestamp: When this snapshot was taken
            - yes_price: YES price
            - no_price: NO price
            - volume: Trading volume
            - open_interest: Open interest
            - spread: Bid-ask spread
        """
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=90)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')

        print(f"\nCollecting historical markets from {start_date} to {end_date}...")

        all_snapshots = []

        # Get list of all dates
        dates = pd.date_range(start=start_date, end=end_date, freq='D')

        for date in dates:
            date_str = date.strftime('%Y-%m-%d')

            try:
                # Get markets for this date (closed markets only)
                markets = self.api.get_weather_markets(
                    location=location,
                    date=date_str,
                    status='closed'
                )

                if not markets:
                    print(f"  {date_str}: No closed markets found")
                    continue

                print(f"  {date_str}: Found {len(markets)} markets")

                # For each market, get historical snapshots
                for market in markets:
                    try:
                        history = self.api.get_market_history(
                            ticker=market['ticker'],
                            start_date=date_str,
                            end_date=date_str
                        )

                        # Process each snapshot
                        for snapshot in history:
                            all_snapshots.append({
                                'date': date_str,
                                'location': location,
                                'ticker': market['ticker'],
                                'market_type': market.get('market_type'),
                                'threshold_lower': market.get('threshold_lower'),
                                'threshold_upper': market.get('threshold_upper'),
                                'timestamp': snapshot.get('ts'),
                                'yes_price': snapshot.get('yes_price'),
                                'no_price': snapshot.get('no_price'),
                                'volume': snapshot.get('volume', 0),
                                'open_interest': snapshot.get('open_interest', 0),
                            })

                    except Exception as e:
                        print(f"    ⚠ Error fetching history for {market['ticker']}: {e}")
                        continue

            except Exception as e:
                print(f"  {date_str}: Error fetching markets: {e}")
                continue

        # Convert to DataFrame
        df = pd.DataFrame(all_snapshots)

        if len(df) > 0:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
            df = df.sort_values(['date', 'ticker', 'timestamp'])

            if save:
                output_file = self.data_dir / f'market_history_{location}_{start_date}_to_{end_date}.csv'
                df.to_csv(output_file, index=False)
                print(f"\n✓ Saved {len(df)} snapshots to {output_file}")

        return df

    def collect_actual_outcomes(
        self,
        location: str = 'KDEN',
        start_date: str = None,
        end_date: str = None,
        save: bool = True
    ) -> pd.DataFrame:
        """
        Collect actual observed temperatures.

        Note: You'll need to integrate with your weather data source
        (IEM API, NOAA, etc.) to get historical observations.

        Returns:
            DataFrame with columns:
            - date: Observation date
            - location: Airport code
            - actual_high: Actual max temperature
        """
        # TODO: Integrate with your existing weather data collection
        # For now, placeholder using your existing data files

        print(f"\nCollecting actual outcomes for {location}...")

        # Check for existing weather data
        weather_files = [
            'data/enhanced_training_data.csv',
            'data/nws_training_data.csv',
            'data/raw_weather_data.csv',
        ]

        for filepath in weather_files:
            if os.path.exists(filepath):
                print(f"  Loading from {filepath}")
                df = pd.read_csv(filepath)

                # Standardize column names
                df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')

                # Find temperature column
                temp_col = None
                for col in ['TMAX', 'tmax', 'actual_high', 'max_temp']:
                    if col in df.columns:
                        temp_col = col
                        break

                if temp_col:
                    outcomes = df[['date', temp_col]].copy()
                    outcomes.columns = ['date', 'actual_high']
                    outcomes['location'] = location

                    # Filter date range
                    if start_date:
                        outcomes = outcomes[outcomes['date'] >= start_date]
                    if end_date:
                        outcomes = outcomes[outcomes['date'] <= end_date]

                    if save:
                        output_file = self.data_dir / f'actual_outcomes_{location}.csv'
                        outcomes.to_csv(output_file, index=False)
                        print(f"✓ Saved {len(outcomes)} outcomes to {output_file}")

                    return outcomes

        print("⚠ No weather data found. Please run weather data collection first.")
        return pd.DataFrame()

    def generate_training_labels(
        self,
        market_snapshots: pd.DataFrame,
        actual_outcomes: pd.DataFrame,
        hours_before_close: int = 2
    ) -> pd.DataFrame:
        """
        Generate training labels by matching market snapshots with outcomes.

        Args:
            market_snapshots: Historical market data
            actual_outcomes: Actual temperature observations
            hours_before_close: Use snapshots X hours before market close

        Returns:
            DataFrame with features and labels:
            - All market features
            - actual_outcome: 1 if YES won, 0 if NO won
            - profit_if_bought_yes: Profit from buying YES
            - should_trade: Binary label (1 if profitable)
        """
        print("\nGenerating training labels...")

        # Merge market data with actual outcomes
        labeled_data = []

        for _, outcome in actual_outcomes.iterrows():
            date = outcome['date']
            actual_temp = outcome['actual_high']

            # Get all market snapshots for this date
            date_markets = market_snapshots[market_snapshots['date'] == date]

            if len(date_markets) == 0:
                continue

            # For each market, find snapshot close to settlement
            for ticker in date_markets['ticker'].unique():
                market_snapshots_ticker = date_markets[date_markets['ticker'] == ticker]

                # Get snapshot from X hours before close
                # (Simplified: use last available snapshot)
                snapshot = market_snapshots_ticker.iloc[-1]

                # Determine if YES won
                market_type = snapshot['market_type']
                lower = snapshot['threshold_lower']
                upper = snapshot['threshold_upper']

                if market_type == 'range':
                    yes_won = (lower <= actual_temp < upper)
                elif market_type == 'upper_tail':
                    yes_won = (actual_temp >= lower)
                elif market_type == 'lower_tail':
                    yes_won = (actual_temp < upper)
                else:
                    continue

                # Calculate profit if bought YES
                yes_price = snapshot['yes_price']
                if pd.isna(yes_price) or yes_price <= 0:
                    continue

                payout = 1.0 if yes_won else 0.0
                profit = payout - yes_price

                # Label as "good trade" if profit > threshold
                should_trade = int(profit > 0.02)  # 2% edge minimum

                labeled_data.append({
                    **snapshot.to_dict(),
                    'actual_temp': actual_temp,
                    'yes_won': int(yes_won),
                    'profit_if_bought_yes': profit,
                    'should_trade': should_trade,
                })

        df = pd.DataFrame(labeled_data)

        print(f"✓ Generated {len(df)} labeled examples")
        print(f"  Positive examples (should_trade=1): {df['should_trade'].sum()}")
        print(f"  Negative examples (should_trade=0): {(1-df['should_trade']).sum()}")

        return df

    def collect_complete_training_data(
        self,
        location: str = 'KDEN',
        start_date: str = None,
        end_date: str = None,
        save: bool = True
    ) -> pd.DataFrame:
        """
        Complete pipeline: Collect markets, outcomes, and generate labels.

        Returns:
            Complete training dataset ready for model training
        """
        print("=" * 80)
        print("COLLECTING COMPLETE TRAINING DATA")
        print("=" * 80)

        # Step 1: Collect historical markets
        markets = self.collect_historical_markets(
            location=location,
            start_date=start_date,
            end_date=end_date,
            save=save
        )

        if len(markets) == 0:
            print("\n⚠ No market data collected. Cannot proceed.")
            return pd.DataFrame()

        # Step 2: Collect actual outcomes
        outcomes = self.collect_actual_outcomes(
            location=location,
            start_date=start_date,
            end_date=end_date,
            save=save
        )

        if len(outcomes) == 0:
            print("\n⚠ No outcome data collected. Cannot proceed.")
            return pd.DataFrame()

        # Step 3: Generate labels
        training_data = self.generate_training_labels(
            market_snapshots=markets,
            actual_outcomes=outcomes
        )

        if save and len(training_data) > 0:
            output_file = self.data_dir / f'training_data_{location}_{start_date}_to_{end_date}.csv'
            training_data.to_csv(output_file, index=False)
            print(f"\n✓ Saved complete training data to {output_file}")

        print("\n" + "=" * 80)
        print("COLLECTION COMPLETE!")
        print("=" * 80)

        return training_data


# Example usage
if __name__ == '__main__':
    # Initialize API
    api = KalshiAPI(demo=True)

    # Create collector
    collector = HistoricalDataCollector(
        kalshi_api=api,
        ensemble_model_path='ensemble/best_ensemble.pkl'
    )

    # Collect last 30 days of data
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')

    training_data = collector.collect_complete_training_data(
        location='KDEN',
        start_date=start_date,
        end_date=end_date,
        save=True
    )

    print(f"\nTraining data shape: {training_data.shape}")
    print(f"\nSample:")
    print(training_data.head())
