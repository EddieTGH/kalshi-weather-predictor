"""
Data Collection Script

This script fetches historical weather data from NOAA's NCDC API
and saves it to a CSV file in a clean, structured format.

Usage:
    python collect_data.py --years 30
"""

import pandas as pd
import argparse
import os
from api import WeatherDataAPI


class DataCollector:
    """
    Handles collection and storage of historical weather data.
    Transforms raw API response into clean CSV format.
    """

    def __init__(self, output_dir: str = "data"):
        """
        Initialize the data collector.

        Args:
            output_dir: Directory to save CSV files (default: 'data')
        """
        self.output_dir = output_dir
        self.api = WeatherDataAPI()

        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)

    def _transform_to_daily_format(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform raw API response into daily format.
        Each row represents one day with columns for each weather metric.

        Args:
            raw_df: Raw DataFrame from API (long format with 'datatype' column)

        Returns:
            DataFrame with one row per day, columns for each metric
        """
        # Convert date column to datetime
        raw_df['date'] = pd.to_datetime(raw_df['date'])

        # Pivot the data: rows = dates, columns = datatypes (TMAX, TMIN, etc.)
        daily_df = raw_df.pivot_table(
            index='date',
            columns='datatype',
            values='value',
            aggfunc='first'  # Take first value if duplicates
        ).reset_index()

        # Sort by date
        daily_df = daily_df.sort_values('date').reset_index(drop=True)

        return daily_df

    def collect_and_save(
        self,
        years: int = 30,
        end_date: str = None,
        filename: str = "raw_weather_data_new.csv"
    ) -> str:
        """
        Fetch historical data and save to CSV.

        Args:
            years: Number of years of historical data to fetch
            end_date: End date in 'YYYY-MM-DD' format (default: today)
            filename: Name of output CSV file

        Returns:
            Path to saved CSV file
        """
        print(f"Starting data collection for {years} years...")

        # Fetch raw data from API
        raw_df = self.api.fetch_historical_data(years=years, end_date=end_date)

        if raw_df is None or raw_df.empty:
            raise ValueError("No data retrieved from API")

        # Transform to daily format
        print("\nTransforming data to daily format...")
        daily_df = self._transform_to_daily_format(raw_df)

        # Save to CSV
        output_path = os.path.join(self.output_dir, filename)
        daily_df.to_csv(output_path, index=False)

        print(f"\nData saved to: {output_path}")
        print(f"Date range: {daily_df['date'].min()} to {daily_df['date'].max()}")
        print(f"Total days: {len(daily_df)}")
        print(f"Columns: {list(daily_df.columns)}")

        # Show summary statistics
        print("\nSummary statistics:")
        print(daily_df.describe())

        return output_path

    def update_existing_data(
        self,
        filename: str = "raw_weather_data.csv",
        new_years: int = 1
    ) -> str:
        """
        Update existing CSV with new data (useful for adding recent data).

        Args:
            filename: Name of existing CSV file
            new_years: Number of recent years to fetch and append

        Returns:
            Path to updated CSV file
        """
        filepath = os.path.join(self.output_dir, filename)

        if not os.path.exists(filepath):
            print(f"File {filepath} doesn't exist. Creating new file...")
            return self.collect_and_save(years=new_years, filename=filename)

        # Load existing data
        existing_df = pd.read_csv(filepath)
        existing_df['date'] = pd.to_datetime(existing_df['date'])

        # Find the last date in existing data
        last_date = existing_df['date'].max()
        print(f"Last date in existing data: {last_date}")

        # Fetch new data from day after last_date
        from datetime import datetime, timedelta
        start_date = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")
        end_date = datetime.now().strftime("%Y-%m-%d")

        print(f"Fetching new data from {start_date} to {end_date}...")

        raw_df = self.api.fetch_data_range(start_date, end_date)

        if raw_df is None or raw_df.empty:
            print("No new data to add.")
            return filepath

        # Transform and append
        new_df = self._transform_to_daily_format(raw_df)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)

        # Remove duplicates and sort
        combined_df = combined_df.drop_duplicates(subset='date').sort_values('date').reset_index(drop=True)

        # Save updated data
        combined_df.to_csv(filepath, index=False)

        print(f"\nData updated: {filepath}")
        print(f"Added {len(new_df)} new days")
        print(f"Total days: {len(combined_df)}")

        return filepath


def main():
    """Main entry point for data collection script."""
    parser = argparse.ArgumentParser(description="Collect historical weather data")
    parser.add_argument(
        "--years",
        type=int,
        default=30,
        help="Number of years of historical data to fetch (default: 30)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="raw_weather_data.csv",
        help="Output CSV filename (default: raw_weather_data.csv)"
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update existing CSV with new data instead of fetching all data"
    )

    args = parser.parse_args()

    collector = DataCollector()

    if args.update:
        collector.update_existing_data(filename=args.output)
    else:
        collector.collect_and_save(years=args.years, filename=args.output)


if __name__ == "__main__":
    main()
