"""
Enhanced Forecast Data Collector

Collects daily high temperature forecasts from multiple sources:
- NOAA Weather.gov API (for historical and current forecasts)
- OpenMeteo API (free, no auth required)
- CAN ADD MORE SOURCES LATER FOR MORE AGGREGATE ACCURATE FORECASTS
- Currently enhanced model does not use NOAA Weather.gov data
Creates a dataset of forecast vs actual temperatures for training.
"""
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from typing import Optional, Dict
import time


class DailyForecastCollector:
    """
    Collects daily high temperature forecasts from various sources.
    """

    def __init__(self, lat: float = 39.8561, lon: float = -104.6737):
        """
        Initialize forecast collector.

        Args:
            lat: Latitude (KDEN: 39.8561)
            lon: Longitude (KDEN: -104.6737)
        """
        self.lat = lat
        self.lon = lon

    def fetch_noaa_daily_forecast(self, date: str = None) -> Optional[Dict]:
        """
        Fetch NOAA daily forecast (from weather.gov).

        Args:
            date: Target date (YYYY-MM-DD). If None, fetches current forecast.

        Returns:
            Dict with forecast data or None if error
        """
        try:
            # Get grid point
            points_url = f"https://api.weather.gov/points/{self.lat},{self.lon}"
            headers = {'User-Agent': '(kalshi-predictor, contact@example.com)'}

            points_response = requests.get(points_url, headers=headers, timeout=10)
            points_response.raise_for_status()
            points_data = points_response.json()

            # Get daily forecast URL
            forecast_url = points_data['properties']['forecast']

            # Fetch daily forecast
            forecast_response = requests.get(forecast_url, headers=headers, timeout=10)
            forecast_response.raise_for_status()
            forecast_data = forecast_response.json()

            # Parse periods (day and night)
            forecasts = []
            for period in forecast_data['properties']['periods']:
                period_date = period['startTime'][:10]  # YYYY-MM-DD

                forecast_info = {
                    'date': period_date,
                    'name': period['name'],
                    'temperature': period['temperature'],
                    'temperatureUnit': period['temperatureUnit'],
                    'isDaytime': period['isDaytime'],
                    'shortForecast': period.get('shortForecast', ''),
                    'windSpeed': period.get('windSpeed', ''),
                    'probabilityOfPrecipitation': period.get('probabilityOfPrecipitation', {}).get('value', None)
                }
                forecasts.append(forecast_info)

            return forecasts

        except Exception as e:
            print(f"✗ NOAA forecast error: {e}")
            return None

    def fetch_openmeteo_forecast(
        self,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """
        Fetch OpenMeteo daily forecast archive.

        OpenMeteo provides historical forecasts (what was forecasted on each day).

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with forecasted daily highs
        """
        try:
            url = "https://archive-api.open-meteo.com/v1/archive"

            params = {
                'latitude': self.lat,
                'longitude': self.lon,
                'start_date': start_date,
                'end_date': end_date,
                'daily': 'temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max',
                'temperature_unit': 'fahrenheit',
                'windspeed_unit': 'mph',
                'timezone': 'America/Denver'
            }

            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            # Parse daily data
            df = pd.DataFrame({
                'date': data['daily']['time'],
                'forecast_high': data['daily']['temperature_2m_max'],
                'forecast_low': data['daily']['temperature_2m_min'],
                'forecast_precip': data['daily']['precipitation_sum'],
                'forecast_wind': data['daily']['windspeed_10m_max']
            })

            df['date'] = pd.to_datetime(df['date']).dt.date

            return df

        except Exception as e:
            print(f"✗ OpenMeteo error: {e}")
            return None

    def collect_historical_forecasts(
        self,
        start_date: str,
        end_date: str,
        chunk_days: int = 90
    ) -> Optional[pd.DataFrame]:
        """
        Collect historical forecasts from OpenMeteo.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            chunk_days: Days per API request

        Returns:
            DataFrame with historical forecasts
        """
        print("\n" + "=" * 80)
        print("COLLECTING HISTORICAL FORECASTS (OpenMeteo)")
        print("=" * 80)

        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)

        print(f"\nPeriod: {start_date} to {end_date}")
        print(f"Location: KDEN (lat={self.lat}, lon={self.lon})")

        all_forecasts = []
        current_start = start_dt

        chunk_num = 1
        while current_start < end_dt:
            current_end = min(current_start + timedelta(days=chunk_days - 1), end_dt)

            chunk_start_str = current_start.strftime("%Y-%m-%d")
            chunk_end_str = current_end.strftime("%Y-%m-%d")

            print(f"\nChunk {chunk_num}: {chunk_start_str} to {chunk_end_str}")

            df_chunk = self.fetch_openmeteo_forecast(chunk_start_str, chunk_end_str)

            if df_chunk is not None and not df_chunk.empty:
                all_forecasts.append(df_chunk)
                print(f"  ✓ Retrieved {len(df_chunk)} days")
            else:
                print(f"  ✗ Failed to retrieve data")

            current_start = current_end + timedelta(days=1)
            chunk_num += 1

            # Be nice to the API
            time.sleep(0.5)

        if all_forecasts:
            combined_df = pd.concat(all_forecasts, ignore_index=True)
            combined_df = combined_df.sort_values('date').reset_index(drop=True)

            print("\n" + "=" * 80)
            print(f"✓ Total forecast days collected: {len(combined_df):,}")
            print(f"  Date range: {combined_df['date'].min()} to {combined_df['date'].max()}")
            print(f"  Forecast high range: {combined_df['forecast_high'].min():.1f}°F to {combined_df['forecast_high'].max():.1f}°F")
            print("=" * 80)

            return combined_df
        else:
            print("\n✗ No forecast data collected")
            return None

    def get_current_noaa_forecast(self) -> Optional[Dict]:
        """
        Get current NOAA daily forecast for next 7 days.

        Returns:
            Dict mapping date -> forecasted high temp
        """
        forecasts = self.fetch_noaa_daily_forecast()

        if not forecasts:
            return None

        # Extract daily highs (daytime periods only)
        daily_highs = {}
        for period in forecasts:
            if period['isDaytime']:
                date = period['date']
                temp = period['temperature']
                if date not in daily_highs:
                    daily_highs[date] = temp

        return daily_highs


# Example usage and testing
if __name__ == "__main__":
    print("Enhanced Forecast Data Collector - Test")
    print("=" * 80)

    collector = DailyForecastCollector()

    # Test 1: Get current NOAA forecast
    print("\n1. Current NOAA Forecast (Next 7 Days)")
    print("-" * 80)
    current_forecast = collector.get_current_noaa_forecast()
    if current_forecast:
        for date, temp in sorted(current_forecast.items()):
            print(f"  {date}: {temp}°F")
    else:
        print("  (Network access required)")

    # Test 2: Historical forecasts from OpenMeteo
    print("\n\n2. Historical Forecasts (OpenMeteo Archive)")
    print("-" * 80)
    print("\nFetching last 30 days of historical forecasts...")

    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=30)

    df_historical = collector.collect_historical_forecasts(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d")
    )

    if df_historical is not None:
        print("\nSample of historical forecasts:")
        print(df_historical.head(10))
    else:
        print("  (Network access required)")

    print("\n" + "=" * 80)
    print("To collect forecasts for model training:")
    print("  collector = DailyForecastCollector()")
    print("  df = collector.collect_historical_forecasts('2022-11-01', '2025-11-26')")
    print("  df.to_csv('data/forecast_history.csv', index=False)")
