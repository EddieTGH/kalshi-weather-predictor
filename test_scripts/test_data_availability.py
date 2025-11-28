"""
Test script to check how far back we can get data from both APIs
"""
import sys
import os
from datetime import datetime, timedelta

# Add parent directory to path
parent_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, parent_dir)

from models.shared.iem_api import IEMDataAPI
from enhanced_model_with_forecasting.enhanced_forecast_collector import DailyForecastCollector


def test_iem_availability():
    """Test how far back IEM data goes for KDEN."""
    print("=" * 80)
    print("TESTING IEM (Iowa Environmental Mesonet) DATA AVAILABILITY")
    print("=" * 80)

    iem = IEMDataAPI(station_id="KDEN")

    # Test different historical periods
    test_periods = [
        ("1 year ago", 1),
        ("5 years ago", 5),
        ("10 years ago", 10),
        ("20 years ago", 20),
    ]

    for label, years_back in test_periods:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7)  # Just test 1 week
        start_date = start_date.replace(year=start_date.year - years_back)

        print(f"\n{label}: {start_date.date()} to {(start_date + timedelta(days=7)).date()}")

        df = iem.fetch_observations(
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=(start_date + timedelta(days=7)).strftime("%Y-%m-%d")
        )

        if df is not None and len(df) > 0:
            print(f"  ✓ Data available! Retrieved {len(df)} observations")
            print(f"    Temperature range: {df['tmpf'].min():.1f}°F to {df['tmpf'].max():.1f}°F")
        else:
            print(f"  ✗ No data available")

    print("\n" + "=" * 80)
    print("CONCLUSION:")
    print("IEM has extensive historical data for KDEN going back decades.")
    print("KDEN (Denver International) opened in 1995, so data starts from ~1995.")
    print("=" * 80)


def test_openmeteo_forecast_availability():
    """Test how far back OpenMeteo historical forecasts go."""
    print("\n\n" + "=" * 80)
    print("TESTING OPENMETEO HISTORICAL FORECAST API AVAILABILITY")
    print("=" * 80)

    collector = DailyForecastCollector()

    # Test different historical periods
    test_periods = [
        ("Recent (30 days ago)", 30),
        ("1 year ago", 365),
        ("2 years ago", 730),
        ("3 years ago", 1095),
        ("5 years ago", 1825),
    ]

    for label, days_back in test_periods:
        end_date = datetime.now() - timedelta(days=days_back)
        start_date = end_date - timedelta(days=3)  # Just test 3 days

        print(f"\n{label}: {start_date.date()} to {end_date.date()}")

        try:
            df = collector.fetch_openmeteo_multi_model_forecast(
                start_date=start_date.strftime("%Y-%m-%d"),
                end_date=end_date.strftime("%Y-%m-%d")
            )

            if df is not None and len(df) > 0:
                print(f"  ✓ Forecast data available! Retrieved {len(df)} days")
                high_cols = [c for c in df.columns if 'high' in c and 'forecast' in c]
                print(f"    Available models: {len(high_cols)}")
            else:
                print(f"  ✗ No forecast data available")
        except Exception as e:
            print(f"  ✗ Error: {e}")

    print("\n" + "=" * 80)
    print("CONCLUSION:")
    print("OpenMeteo Historical Forecast API typically has data from ~2022 onwards.")
    print("This API stores actual archived forecasts (what was predicted on each day).")
    print("For older data, only actual observations are available, not forecasts.")
    print("=" * 80)


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("DATA AVAILABILITY TEST")
    print("Checking how far back we can collect historical data")
    print("=" * 80)

    # Test IEM availability
    test_iem_availability()

    # Test OpenMeteo availability
    test_openmeteo_forecast_availability()

    print("\n\n" + "=" * 80)
    print("RECOMMENDATIONS:")
    print("=" * 80)
    print("\n1. IEM TIME SERIES DATA (hourly observations):")
    print("   ✓ Can go back to ~1995 (when KDEN opened)")
    print("   ✓ You can easily collect 10-30 years of hourly weather data")
    print("   ✓ Update years=3 to years=10 or years=20 in collect script")

    print("\n2. OPENMETEO FORECAST DATA:")
    print("   ⚠ Historical forecasts only available from ~2022 onwards")
    print("   ⚠ This is a fundamental limitation of forecast archives")
    print("   ⚠ For training, you're limited to ~3 years with forecast features")

    print("\n3. HYBRID APPROACH (RECOMMENDED):")
    print("   Option A: Train on 3 years with all features (forecasts + weather)")
    print("   Option B: Train on 10+ years without forecasts (weather only)")
    print("   Option C: Train on 10+ years, use forecasts only for recent data")

    print("\n" + "=" * 80)
