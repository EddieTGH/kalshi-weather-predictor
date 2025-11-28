"""
Quick test script for the prediction system.
Tests data fetching and feature creation without making actual prediction.
"""
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.shared.iem_api import IEMDataAPI
from enhanced_model_with_forecasting.enhanced_forecast_collector import DailyForecastCollector


def test_iem_observations():
    """Test fetching IEM observations."""
    print("=" * 80)
    print("TEST 1: IEM Observations")
    print("=" * 80)

    # Test with yesterday's data
    test_date = (datetime.now() - timedelta(days=1)).date()
    print(f"\nTesting with date: {test_date}")

    iem = IEMDataAPI(station_id="KDEN")
    df = iem.fetch_observations(
        start_date=test_date.strftime("%Y-%m-%d"),
        end_date=test_date.strftime("%Y-%m-%d"),
        include_hourly=True,
        include_5min=True
    )

    if df is not None and not df.empty:
        print(f"✓ Success! Retrieved {len(df)} observations")
        print(f"  Columns: {df.columns.tolist()}")
        print(f"  Temperature range: {df['tmpf'].min():.1f}°F to {df['tmpf'].max():.1f}°F")

        # Check weather variables
        weather_vars = ['dwpf', 'sknt', 'relh', 'p01i']
        available = [v for v in weather_vars if v in df.columns and df[v].notna().any()]
        print(f"  Weather variables: {', '.join(available)}")

        return True
    else:
        print("✗ Failed to retrieve observations")
        return False


def test_forecast_current():
    """Test fetching current forecasts."""
    print("\n" + "=" * 80)
    print("TEST 2: Current Forecasts")
    print("=" * 80)

    collector = DailyForecastCollector()

    print("\nFetching current multi-model forecast...")
    df = collector.fetch_current_multi_model_forecast(
        models=['gfs_seamless', 'icon_seamless', 'gem_seamless'],
        forecast_days=3
    )

    if df is not None and not df.empty:
        print(f"✓ Success! Retrieved forecasts for {len(df)} days")
        print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"  Columns: {len(df.columns)}")

        # Show today's forecast
        today = datetime.now().date()
        today_forecast = df[df['date'] == today]
        if not today_forecast.empty:
            print(f"\nToday's ensemble forecast:")
            print(f"  High: {today_forecast['forecast_ensemble_high_mean'].iloc[0]:.1f}°F "
                  f"(±{today_forecast['forecast_ensemble_high_std'].iloc[0]:.1f}°F)")

        return True
    else:
        print("✗ Failed to retrieve forecasts")
        return False


def test_forecast_historical():
    """Test fetching historical forecasts."""
    print("\n" + "=" * 80)
    print("TEST 3: Historical Forecasts")
    print("=" * 80)

    # Test with a date from 2 weeks ago
    test_date = (datetime.now() - timedelta(days=14)).date()
    print(f"\nTesting with date: {test_date}")

    collector = DailyForecastCollector()

    date_str = test_date.strftime("%Y-%m-%d")
    df = collector.fetch_openmeteo_multi_model_forecast(
        start_date=date_str,
        end_date=date_str,
        models=['gfs_seamless', 'icon_seamless', 'gem_seamless']
    )

    if df is not None and not df.empty:
        print(f"✓ Success! Retrieved historical forecast for {test_date}")
        print(f"  Models: {[col.replace('forecast_', '').replace('_high', '') for col in df.columns if '_high' in col and 'ensemble' not in col]}")

        return True
    else:
        print("✗ Failed to retrieve historical forecast")
        print("  Note: Historical forecasts may not be available for very recent dates")
        return False


def test_lag_features():
    """Test fetching lag features."""
    print("\n" + "=" * 80)
    print("TEST 4: Lag Features (Previous Days' TMAX)")
    print("=" * 80)

    # Test with last 3 days
    end_date = (datetime.now() - timedelta(days=1)).date()
    start_date = end_date - timedelta(days=2)

    print(f"\nFetching lag data: {start_date} to {end_date}")

    iem = IEMDataAPI(station_id="KDEN")
    df = iem.fetch_observations(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d"),
        include_hourly=True,
        include_5min=True
    )

    if df is not None and not df.empty:
        # Calculate daily max
        df['date'] = df['valid'].dt.date
        daily_max = df.groupby('date')['tmpf'].max().reset_index()
        daily_max.columns = ['date', 'TMAX']

        print(f"✓ Success! Retrieved {len(daily_max)} days of TMAX:")
        for _, row in daily_max.iterrows():
            print(f"  {row['date']}: {row['TMAX']:.1f}°F")

        return True
    else:
        print("✗ Failed to retrieve lag features")
        return False


def main():
    print("=" * 80)
    print("PREDICTION SYSTEM TEST SUITE")
    print("=" * 80)
    print("\nThis will test all data sources needed for predictions.")
    print("Note: Requires internet connection to access IEM and OpenMeteo APIs.\n")

    results = []

    # Run tests
    results.append(("IEM Observations", test_iem_observations()))
    results.append(("Current Forecasts", test_forecast_current()))
    results.append(("Historical Forecasts", test_forecast_historical()))
    results.append(("Lag Features", test_lag_features()))

    # Print summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")

    print(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        print("\n✓ All tests passed! Prediction system is ready to use.")
        print("\nNext steps:")
        print("  1. Run a prediction: python predict_with_enhanced_model.py")
        print("  2. Read the docs: cat PREDICTION_USAGE.md")
    else:
        print("\n⚠ Some tests failed. Check error messages above.")
        print("  Common issues:")
        print("  - No internet connection")
        print("  - IEM/OpenMeteo API temporarily unavailable")
        print("  - Historical data not yet available for recent dates")

    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTests interrupted by user")
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
