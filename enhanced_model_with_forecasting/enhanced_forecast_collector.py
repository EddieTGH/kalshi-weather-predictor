"""
Enhanced Forecast Data Collector

Collects comprehensive daily weather forecasts from multiple sources for robust model training:

DATA SOURCES:
- OpenMeteo Archive API: Historical weather observations (what actually happened)
- OpenMeteo Historical Forecast API: Archived forecasts from multiple models
  * GFS (NOAA), ECMWF (European), ICON (German), GEM (Canadian), etc.
- IEM (Iowa Environmental Mesonet): NOAA/NWS historical observations
- NOAA Weather.gov API: Current 7-day forecasts

FORECAST MODES:
1. BASIC: 4 core variables (temp high/low, precip, wind)
2. ENHANCED: 20+ variables (humidity, pressure, dewpoint, cloud cover, feels-like, etc.)
3. MULTI-MODEL: Ensemble predictions from 4+ weather models with uncertainty metrics

RECOMMENDED USAGE:
For production models, use enhanced=True to get the most robust forecast dataset:
  collector = DailyForecastCollector()
  df = collector.collect_historical_forecasts(
      start_date='2022-11-01',
      end_date='2025-11-26',
      enhanced=True  # Gets 20+ weather variables
  )

This provides comprehensive features for ML model training and evaluation.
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

    # def fetch_noaa_daily_forecast(self, date: str = None) -> Optional[Dict]:
    #     """
    #     Fetch NOAA daily forecast (from weather.gov).

    #     Args:
    #         date: Target date (YYYY-MM-DD). If None, fetches current forecast.

    #     Returns:
    #         Dict with forecast data or None if error
    #     """
    #     try:
    #         # Get grid point
    #         points_url = f"https://api.weather.gov/points/{self.lat},{self.lon}"
    #         headers = {'User-Agent': '(kalshi-predictor, contact@example.com)'}

    #         points_response = requests.get(points_url, headers=headers, timeout=10)
    #         points_response.raise_for_status()
    #         points_data = points_response.json()

    #         # Get daily forecast URL
    #         forecast_url = points_data['properties']['forecast']

    #         # Fetch daily forecast
    #         forecast_response = requests.get(forecast_url, headers=headers, timeout=10)
    #         forecast_response.raise_for_status()
    #         forecast_data = forecast_response.json()

    #         # Parse periods (day and night)
    #         forecasts = []
    #         for period in forecast_data['properties']['periods']:
    #             period_date = period['startTime'][:10]  # YYYY-MM-DD

    #             forecast_info = {
    #                 'date': period_date,
    #                 'name': period['name'],
    #                 'temperature': period['temperature'],
    #                 'temperatureUnit': period['temperatureUnit'],
    #                 'isDaytime': period['isDaytime'],
    #                 'shortForecast': period.get('shortForecast', ''),
    #                 'windSpeed': period.get('windSpeed', ''),
    #                 'probabilityOfPrecipitation': period.get('probabilityOfPrecipitation', {}).get('value', None)
    #             }
    #             forecasts.append(forecast_info)

    #         return forecasts

    #     except Exception as e:
    #         print(f"✗ NOAA forecast error: {e}")
    #         return None

    # def fetch_openmeteo_archived_temperatures(
    #     self,
    #     start_date: str,
    #     end_date: str,
    #     enhanced: bool = False
    # ) -> Optional[pd.DataFrame]:
    #     """
    #     Fetch OpenMeteo daily forecast archive.

    #     OpenMeteo provides historical forecasts (what was forecasted on each day).

    #     Args:
    #         start_date: Start date (YYYY-MM-DD)
    #         end_date: End date (YYYY-MM-DD)
    #         enhanced: If True, fetch additional variables for more robust forecasts

    #     Returns:
    #         DataFrame with forecasted daily highs
    #     """
    #     try:
    #         url = "https://archive-api.open-meteo.com/v1/archive"

    #         # Basic variables (always included)
    #         basic_vars = [
    #             'temperature_2m_max',
    #             'temperature_2m_min',
    #             'precipitation_sum',
    #             'windspeed_10m_max'
    #         ]

    #         # Enhanced variables for more robust forecasting
    #         enhanced_vars = [
    #             'temperature_2m_mean',           # Mean temp
    #             'apparent_temperature_max',      # Feels-like temp
    #             'apparent_temperature_min',
    #             'precipitation_probability_max', # Chance of precip
    #             'precipitation_hours',           # Duration of precip
    #             'weathercode',                   # Weather condition code
    #             'windgusts_10m_max',            # Wind gusts
    #             'winddirection_10m_dominant',   # Wind direction
    #             'cloud_cover_mean',             # Cloud coverage
    #             'relative_humidity_2m_mean',    # Humidity
    #             'relative_humidity_2m_max',
    #             'relative_humidity_2m_min',
    #             'dewpoint_2m_mean',             # Dewpoint
    #             'surface_pressure_mean',        # Atmospheric pressure
    #             'shortwave_radiation_sum',      # Solar radiation
    #             'et0_fao_evapotranspiration',   # Evapotranspiration
    #             'rain_sum',                     # Rain vs snow
    #             'snowfall_sum'                  # Snowfall amount
    #         ]

    #         daily_vars = ','.join(basic_vars + (enhanced_vars if enhanced else []))

    #         params = {
    #             'latitude': self.lat,
    #             'longitude': self.lon,
    #             'start_date': start_date,
    #             'end_date': end_date,
    #             'daily': daily_vars,
    #             'temperature_unit': 'fahrenheit',
    #             'windspeed_unit': 'mph',
    #             'precipitation_unit': 'inch',
    #             'timezone': 'America/Denver'
    #         }

    #         response = requests.get(url, params=params, timeout=30)
    #         response.raise_for_status()
    #         data = response.json()

    #         # Build DataFrame dynamically based on what was requested
    #         df_dict = {'date': data['daily']['time']}

    #         # Map API variables to friendly column names
    #         var_mapping = {
    #             'temperature_2m_max': 'forecast_high',
    #             'temperature_2m_min': 'forecast_low',
    #             'temperature_2m_mean': 'forecast_temp_mean',
    #             'apparent_temperature_max': 'forecast_feels_like_high',
    #             'apparent_temperature_min': 'forecast_feels_like_low',
    #             'precipitation_sum': 'forecast_precip',
    #             'precipitation_probability_max': 'forecast_precip_prob',
    #             'precipitation_hours': 'forecast_precip_hours',
    #             'rain_sum': 'forecast_rain',
    #             'snowfall_sum': 'forecast_snow',
    #             'weathercode': 'forecast_weather_code',
    #             'windspeed_10m_max': 'forecast_wind',
    #             'windgusts_10m_max': 'forecast_wind_gusts',
    #             'winddirection_10m_dominant': 'forecast_wind_direction',
    #             'cloud_cover_mean': 'forecast_cloud_cover',
    #             'relative_humidity_2m_mean': 'forecast_humidity_mean',
    #             'relative_humidity_2m_max': 'forecast_humidity_max',
    #             'relative_humidity_2m_min': 'forecast_humidity_min',
    #             'dewpoint_2m_mean': 'forecast_dewpoint',
    #             'surface_pressure_mean': 'forecast_pressure',
    #             'shortwave_radiation_sum': 'forecast_solar_radiation',
    #             'et0_fao_evapotranspiration': 'forecast_evapotranspiration'
    #         }

    #         # Add all available variables to DataFrame
    #         for api_var, friendly_name in var_mapping.items():
    #             if api_var in data['daily']:
    #                 df_dict[friendly_name] = data['daily'][api_var]

    #         df = pd.DataFrame(df_dict)
    #         df['date'] = pd.to_datetime(df['date']).dt.date

    #         return df

    #     except Exception as e:
    #         print(f"✗ OpenMeteo error: {e}")
    #         return None

    def fetch_openmeteo_multi_model_forecast(
        self,
        start_date: str,
        end_date: str,
        models: list = None
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical forecasts from multiple weather models for ensemble forecasting.

        This uses the Historical Forecast API (not Archive API) to get predictions
        from different weather models (GFS, ECMWF, ICON, etc.).

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            models: List of model names. If None, uses recommended models.
                   Options: 'gfs_seamless', 'ecmwf_ifs04', 'icon_seamless',
                           'gem_seamless', 'meteofrance_seamless', etc.

        Returns:
            DataFrame with forecasts from multiple models
        """
        try:
            # Default to best global models if not specified
            if models is None:
                models = [
                    'gfs_seamless',        # NOAA GFS (US standard)
                    'icon_seamless',       # DWD ICON (German)
                    'gem_seamless'         # Canadian GEM
                ]

            url = "https://historical-forecast-api.open-meteo.com/v1/forecast"

            all_model_data = []

            for model in models:
                print(f"  Fetching {model}...")

                params = {
                    'latitude': self.lat,
                    'longitude': self.lon,
                    'start_date': start_date,
                    'end_date': end_date,
                    'daily': 'temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,weathercode,windspeed_10m_max',
                    'temperature_unit': 'fahrenheit',
                    'precipitation_unit': 'inch',
                    'windspeed_unit': 'mph',
                    'timezone': 'America/Denver',
                    'models': model
                }

                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()

                # Parse model forecast
                model_df = pd.DataFrame({
                    'date': data['daily']['time'],
                    f'forecast_{model}_high': data['daily']['temperature_2m_max'],
                    f'forecast_{model}_low': data['daily']['temperature_2m_min'],
                    f'forecast_{model}_precip': data['daily']['precipitation_sum'],
                    f'forecast_{model}_precip_prob': data['daily'].get('precipitation_probability_max', [None] * len(data['daily']['time'])),
                    f'forecast_{model}_weather_code': data['daily'].get('weathercode', [None] * len(data['daily']['time'])),
                    f'forecast_{model}_wind': data['daily'].get('windspeed_10m_max', [None] * len(data['daily']['time']))
                })

                model_df['date'] = pd.to_datetime(model_df['date']).dt.date
                all_model_data.append(model_df)

                # Be nice to API
                time.sleep(0.3)

            # Merge all models on date
            if all_model_data:
                combined_df = all_model_data[0]
                for df in all_model_data[1:]:
                    combined_df = pd.merge(combined_df, df, on='date', how='outer')

                # Calculate ensemble mean and spread
                high_cols = [col for col in combined_df.columns if col.endswith('_high')]
                low_cols = [col for col in combined_df.columns if col.endswith('_low')]

                combined_df['forecast_ensemble_high_mean'] = combined_df[high_cols].mean(axis=1)
                combined_df['forecast_ensemble_high_std'] = combined_df[high_cols].std(axis=1)
                combined_df['forecast_ensemble_low_mean'] = combined_df[low_cols].mean(axis=1)
                combined_df['forecast_ensemble_low_std'] = combined_df[low_cols].std(axis=1)

                return combined_df
            else:
                return None

        except Exception as e:
            print(f"✗ Multi-model forecast error: {e}")
            return None

    def fetch_current_multi_model_forecast(
        self,
        models: list = None,
        forecast_days: int = 7
    ) -> Optional[pd.DataFrame]:
        """
        Fetch CURRENT/FUTURE forecasts from multiple weather models.

        *** USE THIS FOR REAL-TIME PREDICTIONS ***

        This gets the LATEST forecasts from multiple models for the next 7-16 days.
        When you run your prediction script at noon, this function gives you today's
        forecast data from all models.

        Args:
            models: List of model names. If None, uses recommended models.
                   Options: 'gfs_seamless', 'ecmwf_ifs04', 'icon_seamless',
                           'gem_seamless', etc.
            forecast_days: Number of days to forecast (default 7, max 16)

        Returns:
            DataFrame with current forecasts from multiple models

        Example:
            # Run this at noon to get today's forecast
            collector = DailyForecastCollector()
            df = collector.fetch_current_multi_model_forecast()
            # Returns forecasts for the next 7 days from 4 models
        """
        try:
            # Default to best global models if not specified
            if models is None:
                models = [
                    'gfs_seamless',        # NOAA GFS (US standard)
                    'icon_seamless',       # DWD ICON (German)
                    'gem_seamless'         # Canadian GEM
                ]

            # IMPORTANT: Different endpoint for current forecasts!
            url = "https://api.open-meteo.com/v1/forecast"

            all_model_data = []

            for model in models:
                print(f"  Fetching current forecast from {model}...")

                params = {
                    'latitude': self.lat,
                    'longitude': self.lon,
                    'forecast_days': forecast_days,
                    'daily': 'temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,weathercode,windspeed_10m_max',
                    'temperature_unit': 'fahrenheit',
                    'precipitation_unit': 'inch',
                    'windspeed_unit': 'mph',
                    'timezone': 'America/Denver',
                    'models': model
                }

                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()

                # Parse model forecast
                model_df = pd.DataFrame({
                    'date': data['daily']['time'],
                    f'forecast_{model}_high': data['daily']['temperature_2m_max'],
                    f'forecast_{model}_low': data['daily']['temperature_2m_min'],
                    f'forecast_{model}_precip': data['daily']['precipitation_sum'],
                    f'forecast_{model}_precip_prob': data['daily'].get('precipitation_probability_max', [None] * len(data['daily']['time'])),
                    f'forecast_{model}_weather_code': data['daily'].get('weathercode', [None] * len(data['daily']['time'])),
                    f'forecast_{model}_wind': data['daily'].get('windspeed_10m_max', [None] * len(data['daily']['time']))
                })

                model_df['date'] = pd.to_datetime(model_df['date']).dt.date
                all_model_data.append(model_df)

                # Be nice to API
                time.sleep(0.3)

            # Merge all models on date
            if all_model_data:
                combined_df = all_model_data[0]
                for df in all_model_data[1:]:
                    combined_df = pd.merge(combined_df, df, on='date', how='outer')

                # Calculate ensemble mean and spread
                high_cols = [col for col in combined_df.columns if col.endswith('_high')]
                low_cols = [col for col in combined_df.columns if col.endswith('_low')]

                combined_df['forecast_ensemble_high_mean'] = combined_df[high_cols].mean(axis=1)
                combined_df['forecast_ensemble_high_std'] = combined_df[high_cols].std(axis=1)
                combined_df['forecast_ensemble_low_mean'] = combined_df[low_cols].mean(axis=1)
                combined_df['forecast_ensemble_low_std'] = combined_df[low_cols].std(axis=1)

                # Add forecast issue time
                combined_df['forecast_time'] = datetime.now()

                return combined_df
            else:
                return None

        except Exception as e:
            print(f"✗ Current multi-model forecast error: {e}")
            return None

    def fetch_hourly_forecast(
        self,
        forecast_days: int = 1
    ) -> Optional[pd.DataFrame]:
        """
        Fetch HOURLY forecasts for use in transformer sequences.

        *** USE THIS FOR TRANSFORMER MODEL ***

        Gets hourly temperature forecasts for the next N days.
        This allows the transformer to see what temperature is forecasted
        for each hour in its observation sequence.

        Args:
            forecast_days: Number of days to forecast (default: 1 for today)

        Returns:
            DataFrame with columns:
                - datetime: Timestamp for each hour
                - forecast_temp: Forecasted temperature (°F)

        Example:
            collector = DailyForecastCollector()
            df = collector.fetch_hourly_forecast(forecast_days=1)
            # Returns 24 rows (one per hour) with hourly temperature forecasts
        """
        try:
            url = "https://api.open-meteo.com/v1/forecast"

            params = {
                'latitude': self.lat,
                'longitude': self.lon,
                'hourly': 'temperature_2m',
                'forecast_days': forecast_days,
                'temperature_unit': 'fahrenheit',
                'timezone': 'America/Denver'
            }

            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            # Parse hourly forecasts
            df = pd.DataFrame({
                'datetime': pd.to_datetime(data['hourly']['time']),
                'forecast_temp': data['hourly']['temperature_2m']
            })

            return df

        except Exception as e:
            print(f"✗ Hourly forecast error: {e}")
            return None

    def collect_historical_forecasts(
        self,
        start_date: str,
        end_date: str,
        chunk_days: int = 45,
        gfs_only: bool = False
    ) -> Optional[pd.DataFrame]:
        """
        Collect historical forecasts from OpenMeteo.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            chunk_days: Days per API request
            gfs_only: If True, fetch only GFS model (available back to 2018-01-01, ~8 years)
                     If False, fetch all 3 models: GFS, ICON, GEM (available back to 2022-12-01, ~3 years)

        Returns:
            DataFrame with historical forecasts
        """
        print("\n" + "=" * 80)
        if gfs_only:
            print(f"COLLECTING HISTORICAL FORECASTS FROM GFS MODEL ONLY")
            print(f"(Allows data back to 2018-01-01 - up to 8 years)")
        else:
            print(f"COLLECTING HISTORICAL FORECASTS FROM MULTI-MODEL ENSEMBLE")
            print(f"(GFS + ICON + GEM - available back to 2022-12-01)")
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

            # Choose models based on gfs_only parameter
            models = ['gfs_seamless'] if gfs_only else None  # None defaults to all 3 models
            df_chunk = self.fetch_openmeteo_multi_model_forecast(chunk_start_str, chunk_end_str, models=models)

            if df_chunk is not None and not df_chunk.empty:
                all_forecasts.append(df_chunk)
                print(f"  ✓ Retrieved {len(df_chunk)} days with {len(df_chunk.columns)-1} variables")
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
            print(f"  Total variables: {len(combined_df.columns)-1}")
            print("=" * 80)

            return combined_df
        else:
            print("\n✗ No forecast data collected")
            return None

    # def get_current_noaa_forecast(self) -> Optional[Dict]:
    #     """
    #     Get current NOAA daily forecast for next 7 days.

    #     Returns:
    #         Dict mapping date -> forecasted high temp
    #     """
    #     forecasts = self.fetch_noaa_daily_forecast()

    #     if not forecasts:
    #         return None

    #     # Extract daily highs (daytime periods only)
    #     daily_highs = {}
    #     for period in forecasts:
    #         if period['isDaytime']:
    #             date = period['date']
    #             temp = period['temperature']
    #             if date not in daily_highs:
    #                 daily_highs[date] = temp

    #     return daily_highs


# Example usage and testing
if __name__ == "__main__":
    print("Enhanced Forecast Data Collector - Test")
    print("=" * 80)

    collector = DailyForecastCollector()

    # Test 1: Historical forecasts from OpenMeteo
    print("\n\n2. Historical Forecasts (OpenMeteo Archive)")
    print("-" * 80)
    print("\nFetching last 30 days of historical forecasts...")

    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=30)

    df_historical_forecasts = collector.collect_historical_forecasts(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d")
    )

    if df_historical_forecasts is not None:
        print("\nSample of historical forecasts:")
        print(df_historical_forecasts.head(10))
        print(df_historical_forecasts.columns)
    else:
        print("  (Network access required)")

    # # Test 3: IEM historical data
    # print("\n\n3. IEM Historical Data (NOAA/NWS Archive)")
    # print("-" * 80)
    # print("\nFetching last 30 days from IEM...")

    # df_iem = collector.collect_iem_historical_forecasts(
    #     station='KDEN',
    #     start_date=start_date.strftime("%Y-%m-%d"),
    #     end_date=end_date.strftime("%Y-%m-%d")
    # )

    # if df_iem is not None:
    #     print("\nSample of IEM data:")
    #     print(df_iem.head(10))
    # else:
    #     print("  (Network access required)")

    # # Test 4: Combined multi-source data
    # print("\n\n4. Combined Multi-Source Forecasts")
    # print("-" * 80)
    # print("\nFetching combined data from all sources...")

    # df_combined = collector.collect_combined_forecasts(
    #     start_date=start_date.strftime("%Y-%m-%d"),
    #     end_date=end_date.strftime("%Y-%m-%d"),
    #     station='KDEN'
    # )

    # if df_combined is not None:
    #     print("\nSample of combined data:")
    #     print(df_combined.head(10))
    #     print("\nColumns available:")
    #     print(df_combined.columns.tolist())
    # else:
    #     print("  (Network access required)")

    # print("\n" + "=" * 80)
    # print("USAGE EXAMPLES FOR MODEL TRAINING:")
    # print("=" * 80)

    # print("\n1. BASIC: OpenMeteo with core variables (4 variables):")
    # print("  collector = DailyForecastCollector()")
    # print("  df = collector.collect_historical_forecasts('2022-11-01', '2025-11-26')")
    # print("  df.to_csv('data/forecast_history.csv', index=False)")

    # print("\n2. ENHANCED: OpenMeteo with 20+ weather variables (RECOMMENDED):")
    # print("  df = collector.collect_historical_forecasts('2022-11-01', '2025-11-26', enhanced=True)")
    # print("  # Includes: humidity, pressure, dewpoint, cloud cover, feels-like temps, etc.")
    # print("  df.to_csv('data/forecast_enhanced.csv', index=False)")

    # print("\n3. MULTI-MODEL: Ensemble from multiple weather models:")
    # print("  df_ensemble = collector.fetch_openmeteo_multi_model_forecast('2024-01-01', '2024-12-31')")
    # print("  # Includes: GFS, ECMWF, ICON, GEM models + ensemble mean/std")
    # print("  df_ensemble.to_csv('data/forecast_ensemble.csv', index=False)")

    # print("\n4. IEM: NOAA/NWS historical observations:")
    # print("  df_iem = collector.collect_iem_historical_forecasts('KDEN', '2022-11-01', '2025-11-26')")
    # print("  df_iem.to_csv('data/iem_history.csv', index=False)")

    # print("\n5. COMBINED: Multi-source (OpenMeteo + IEM):")
    # print("  df_combined = collector.collect_combined_forecasts('2022-11-01', '2025-11-26', 'KDEN')")
    # print("  df_combined.to_csv('data/combined_forecasts.csv', index=False)")

    # print("\n" + "=" * 80)
    # print("RECOMMENDED FOR PRODUCTION MODEL:")
    # print("=" * 80)
    # print("Use enhanced=True for maximum forecast robustness:")
    # print("  collector = DailyForecastCollector()")
    # print("  df = collector.collect_historical_forecasts(")
    # print("      start_date='2022-11-01',")
    # print("      end_date='2025-11-26',")
    # print("      enhanced=True  # Get 20+ weather variables")
    # print("  )")
    # print("  df.to_csv('data/robust_forecast_data.csv', index=False)")
    # print("\nThis will give you:")
    # print("  - Temperature (high, low, mean, feels-like)")
    # print("  - Precipitation (amount, probability, hours, rain vs snow)")
    # print("  - Wind (speed, gusts, direction)")
    # print("  - Atmospheric (pressure, humidity, dewpoint, cloud cover)")
    # print("  - Solar radiation & evapotranspiration")
    # print("  - Weather condition codes")
