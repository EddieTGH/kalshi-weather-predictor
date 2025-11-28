"""
Test to find the EXACT cutoff date for OpenMeteo historical forecasts
"""
import sys
import os
from datetime import datetime, timedelta

parent_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, parent_dir)

from enhanced_model_with_forecasting.enhanced_forecast_collector import DailyForecastCollector


def test_specific_year(year):
    """Test if data is available for a specific year."""
    collector = DailyForecastCollector()

    # Test January of that year
    start_date = f"{year}-01-01"
    end_date = f"{year}-01-03"

    print(f"\nTesting {year}: {start_date} to {end_date}")

    try:
        df = collector.fetch_openmeteo_multi_model_forecast(
            start_date=start_date,
            end_date=end_date
        )

        if df is not None and len(df) > 0:
            print(f"  ✓ SUCCESS for {year}")
            return True
        else:
            print(f"  ✗ No data for {year}")
            return False
    except Exception as e:
        print(f"  ✗ Error for {year}: {str(e)[:80]}")
        return False


if __name__ == "__main__":
    print("=" * 80)
    print("FINDING EXACT OPENMETEO CUTOFF DATE")
    print("=" * 80)

    # Test years between 2015 and 2020
    years_to_test = [2015, 2016, 2017, 2018, 2019, 2020]

    results = {}
    for year in years_to_test:
        results[year] = test_specific_year(year)

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    earliest_year = None
    for year in sorted(results.keys()):
        status = "✓ Available" if results[year] else "✗ Not available"
        print(f"{year}: {status}")
        if results[year] and (earliest_year is None or year < earliest_year):
            earliest_year = year

    if earliest_year:
        years_available = datetime.now().year - earliest_year
        print("\n" + "=" * 80)
        print(f"CONCLUSION: OpenMeteo data starts from {earliest_year}")
        print(f"You can collect {years_available} years of forecast data ({earliest_year}-{datetime.now().year})")
        print("=" * 80)
