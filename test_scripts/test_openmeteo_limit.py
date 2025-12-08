"""
Test to find exactly how far back OpenMeteo historical forecasts go
"""
import sys
import os
from datetime import datetime, timedelta

# Add parent directory to path
parent_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, parent_dir)

from enhanced_model_with_forecasting.enhanced_forecast_collector import DailyForecastCollector


def test_openmeteo_limit():
    """Test progressively older dates to find the limit."""
    print("=" * 80)
    print("FINDING OPENMETEO HISTORICAL FORECAST API LIMIT")
    print("=" * 80)

    collector = DailyForecastCollector()

    # Test progressively older periods
    test_years = [3, 5, 7, 10, 12, 15, 20]

    successful_years = []
    failed_years = []

    for years_back in test_years:
        end_date = datetime.now() - timedelta(days=years_back * 365)
        start_date = end_date - timedelta(days=2)  # Just test 2 days

        print(f"\n{'='*80}")
        print(f"Testing {years_back} years ago: {start_date.date()} to {end_date.date()}")
        print('='*80)

        try:
            df = collector.fetch_openmeteo_multi_model_forecast(
                start_date=start_date.strftime("%Y-%m-%d"),
                end_date=end_date.strftime("%Y-%m-%d")
            )

            if df is not None and len(df) > 0:
                print(f"✓ SUCCESS! Retrieved {len(df)} days")
                high_cols = [c for c in df.columns if 'high' in c and 'forecast' in c and 'ensemble' not in c]
                print(f"  Available forecast models: {len(high_cols)}")
                print(f"  Sample high temps: {df['forecast_gfs_seamless_high'].head(3).tolist()}")
                successful_years.append(years_back)
            else:
                print(f"✗ FAILED - No data returned")
                failed_years.append(years_back)
        except Exception as e:
            print(f"✗ FAILED - Error: {str(e)[:100]}")
            failed_years.append(years_back)

    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    if successful_years:
        print(f"\n✓ Data available for: {successful_years} years back")
        print(f"  Oldest successful: {max(successful_years)} years ago ({datetime.now().year - max(successful_years)})")

    if failed_years:
        print(f"\n✗ No data available for: {failed_years} years back")
        if successful_years:
            print(f"  Data cutoff appears to be around {max(successful_years)} years")

    print("\n" + "=" * 80)
    print("CONCLUSION")
    print("=" * 80)

    if successful_years:
        max_years = max(successful_years)
        earliest_year = datetime.now().year - max_years
        print(f"\n✓ OpenMeteo Historical Forecast API has data going back to ~{earliest_year}")
        print(f"  You can collect up to {max_years} years of historical forecasts!")
        print(f"\n  This means you can use:")
        print(f"    - {max_years} years of multi-model forecasts (GFS, ICON, GEM)")
        print(f"    - {max_years} years of ensemble predictions")
        print(f"    - Combined with IEM weather observations from {earliest_year} onwards")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    test_openmeteo_limit()
