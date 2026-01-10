"""
Modular Forecasting System

This module provides a clean, OOP-based approach to fetching weather forecasts
from multiple sources (OpenMeteo and NWS).

Usage:
    collector = ForecastCollector(lat=39.7392, lon=-104.9903)
    forecasts = collector.fetch_all_forecasts(start_date='2025-12-16', end_date='2025-12-23')
"""

from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional, List
import pandas as pd
import requests
import time
import os
import argparse


class ForecastProvider(ABC):
    """Abstract base class for all forecast providers"""

    def __init__(self, lat: float, lon: float):
        """
        Initialize forecast provider with location coordinates

        Args:
            lat: Latitude
            lon: Longitude
        """
        self.lat = lat
        self.lon = lon

    @abstractmethod
    def fetch_forecast(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        Fetch forecast data for given date range

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format

        Returns:
            DataFrame with forecast data, or None if error
        """
        pass

    @abstractmethod
    def get_provider_name(self) -> str:
        """Return the name of this forecast provider"""
        pass


class OpenMeteoProvider(ForecastProvider):
    """
    OpenMeteo forecast provider

    Automatically selects correct endpoint based on date:
    - Historical Forecast API: For past dates or backtesting
    - Current Forecast API: For current/future dates
    """

    def __init__(self, lat: float, lon: float, models: List[str] = None):
        """
        Initialize OpenMeteo provider

        Args:
            lat: Latitude
            lon: Longitude
            models: List of weather models to query. Defaults to GFS, ICON, GEM
        """
        super().__init__(lat, lon)

        # Default to best global models if not specified
        if models is None:
            self.models = [
                'gfs_hrrr', # designed specifically for "nowcasting" (hourly update)
                'ncep_nbm_conus', # statistical blend of many models (including the HRRR, GFS, and others) calibrated to historical error (hourly update)
                'gfs_seamless' # Best Available" Global Forecast System (every 6 hour update)
            ]
        else:
            self.models = models

    def fetch_forecast(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        Fetch OpenMeteo forecast - automatically selects historical vs current endpoint

        Logic:
        - If end_date is in the past: Use historical forecast API
        - If end_date is today or future: Use current forecast API

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with multi-model forecasts and ensemble statistics
        """
        try:
            # Parse dates to determine which endpoint to use
            end_dt = datetime.strptime(end_date, '%Y-%m-%d').date()
            today = datetime.now().date()

            # Select appropriate endpoint based on date
            if end_dt < today:
                return self._fetch_historical(start_date, end_date)
            else:
                return self._fetch_current(start_date, end_date)

        except Exception as e:
            print(f"✗ OpenMeteo fetch error: {e}")
            return None

    def _fetch_historical(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """Fetch historical forecasts (for backtesting past dates)"""

        print(f"[OpenMeteo] Using HISTORICAL FORECAST API for {start_date} to {end_date}")
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast"

        all_model_data = []

        for model in self.models:
            print(f"  Fetching {model}...")

            params = {
                'latitude': self.lat,
                'longitude': self.lon,
                'start_date': start_date,
                'end_date': end_date,
                'hourly': 'temperature_2m',
                'temperature_unit': 'fahrenheit',
                'precipitation_unit': 'inch',
                'windspeed_unit': 'mph',
                'timezone': 'America/Denver',
                'models': model
            }

            # Print URL for user to view source data
            request_url = requests.Request('GET', url, params=params).prepare().url
            print(f"  URL: {request_url}")

            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            # Parse hourly data
            hourly_df = pd.DataFrame({
                'datetime': data['hourly']['time'],
                f'{model}_temp': data['hourly']['temperature_2m'],
            })

            hourly_df['datetime'] = pd.to_datetime(hourly_df['datetime'])
            all_model_data.append(hourly_df)

            # Be nice to API
            time.sleep(0.3)

        # Merge all models on datetime
        if all_model_data:
            combined_df = all_model_data[0]
            for df in all_model_data[1:]:
                combined_df = pd.merge(combined_df, df, on='datetime', how='outer')

            # Calculate ensemble statistics
            combined_df = self._calculate_ensemble_stats(combined_df)

            return combined_df
        else:
            return None

    def _fetch_current(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """Fetch current/future forecasts (for real-time predictions)"""

        print(f"[OpenMeteo] Using CURRENT FORECAST API for {start_date} to {end_date}")
        url = "https://api.open-meteo.com/v1/forecast"

        # Calculate forecast days
        today = datetime.now().date()
        start_dt = datetime.strptime(start_date, '%Y-%m-%d').date()
        end_dt = datetime.strptime(end_date, '%Y-%m-%d').date()
        
        # Previous days: number of days from start_date to yesterday
        if start_dt < today:
            num_previous_days = (min(end_dt, today - timedelta(days=1)) - start_dt).days + 1
            if num_previous_days < 0:
                num_previous_days = 0
        else:
            num_previous_days = 0
        
        # Future days: number of days from today to end_date, inclusive
        if end_dt >= today:
            num_future_days = (end_dt - max(start_dt, today)).days + 1
            if num_future_days < 0:
                num_future_days = 0
        else:
            num_future_days = 0
        
        # forecast_days = (end_dt - start_dt).days + 1

        all_model_data = []

        for model in self.models:
            print(f"  Fetching current forecast from {model}...")

            params = {
                'latitude': self.lat,
                'longitude': self.lon,
                'forecast_days': min(num_future_days, 16),  # API max is 16 days
                'past_days': min(90, num_previous_days),
                'hourly': 'temperature_2m',
                'temperature_unit': 'fahrenheit',
                'precipitation_unit': 'inch',
                'windspeed_unit': 'mph',
                'timezone': 'America/Denver',
                'models': model
            }

            # Print URL for user to view source data
            request_url = requests.Request('GET', url, params=params).prepare().url
            print(f"  URL: {request_url}")

            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            # Parse hourly data
            hourly_df = pd.DataFrame({
                'datetime': data['hourly']['time'],
                f'{model}_temp': data['hourly']['temperature_2m'],
            })

            hourly_df['datetime'] = pd.to_datetime(hourly_df['datetime'])
            all_model_data.append(hourly_df)

            # Be nice to API
            time.sleep(0.3)

        # Merge all models on datetime
        if all_model_data:
            combined_df = all_model_data[0]
            for df in all_model_data[1:]:
                combined_df = pd.merge(combined_df, df, on='datetime', how='outer')

            # Calculate ensemble statistics
            combined_df = self._calculate_ensemble_stats(combined_df)

            return combined_df
        else:
            return None

    def _calculate_ensemble_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate ensemble mean and standard deviation across models"""

        # Find all temperature columns
        temp_cols = [col for col in df.columns if col.endswith('_temp')]
        humidity_cols = [col for col in df.columns if col.endswith('_humidity')]
        precip_cols = [col for col in df.columns if col.endswith('_precip')]
        wind_cols = [col for col in df.columns if col.endswith('_wind')]

        # Calculate ensemble statistics
        if temp_cols:
            df['ensemble_temp_mean'] = df[temp_cols].mean(axis=1)
            df['ensemble_temp_std'] = df[temp_cols].std(axis=1)

        if humidity_cols:
            df['ensemble_humidity_mean'] = df[humidity_cols].mean(axis=1)

        if precip_cols:
            df['ensemble_precip_mean'] = df[precip_cols].mean(axis=1)
            df['ensemble_precip_std'] = df[precip_cols].std(axis=1)

        if wind_cols:
            df['ensemble_wind_mean'] = df[wind_cols].mean(axis=1)

        return df

    def get_provider_name(self) -> str:
        return "OpenMeteo"


class NWSProvider(ForecastProvider):
    """
    National Weather Service (api.weather.gov) forecast provider

    Provides official NOAA forecasts for US locations
    """

    def fetch_forecast(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        Fetch NWS forecast for the given location

        Note: NWS API provides forecasts for the next 7 days only

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with NWS hourly forecast data
        """
        try:
            print(f"[NWS] Fetching forecast for {start_date} to {end_date}")

            # Step 1: Get grid point for this location
            points_url = f"https://api.weather.gov/points/{self.lat},{self.lon}"
            print(f"  Getting grid point: {points_url}")

            headers = {'User-Agent': '(Weather Forecasting App, contact@example.com)'}
            points_response = requests.get(points_url, headers=headers, timeout=30)
            points_response.raise_for_status()
            points_data = points_response.json()

            # Step 2: Get hourly forecast from grid endpoint
            forecast_hourly_url = points_data['properties']['forecastHourly']
            print(f"  Fetching hourly forecast: {forecast_hourly_url}")

            forecast_response = requests.get(forecast_hourly_url, headers=headers, timeout=30)
            forecast_response.raise_for_status()
            forecast_data = forecast_response.json()

            # Step 3: Parse hourly periods
            periods = forecast_data['properties']['periods']

            forecast_list = []
            for period in periods:
                forecast_list.append({
                    'datetime': pd.to_datetime(period['startTime']),
                    'nws_temp': period['temperature'],
                })

            df = pd.DataFrame(forecast_list)

            # Filter to requested date range
            # Make start/end dates timezone-aware to match NWS data
            start_dt = pd.to_datetime(start_date).tz_localize('America/Denver')
            end_dt = (pd.to_datetime(end_date) + timedelta(days=1)).tz_localize('America/Denver')
            df = df[(df['datetime'] >= start_dt) & (df['datetime'] < end_dt)]

            # Remove timezone info for cleaner CSV output (already MST)
            df['datetime'] = df['datetime'].dt.tz_localize(None)

            print(f"  Retrieved {len(df)} hourly forecast periods")
            return df

        except Exception as e:
            print(f"✗ NWS fetch error: {e}")
            return None

    def get_provider_name(self) -> str:
        return "NWS"


class ForecastCollector:
    """
    Main forecasting orchestrator

    Coordinates fetching forecasts from multiple providers and combines results
    """

    def __init__(self, lat: float, lon: float):
        """
        Initialize forecast collector with location

        Args:
            lat: Latitude
            lon: Longitude
        """
        self.lat = lat
        self.lon = lon

        # Initialize all forecast providers
        self.providers = [
            OpenMeteoProvider(lat, lon),
            NWSProvider(lat, lon)
        ]

    def fetch_all_forecasts(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Fetch forecasts from all available providers and merge into single DataFrame

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            Single DataFrame with all model temperatures merged by datetime,
            including ensemble statistics calculated across all models
        """
        print(f"\n{'='*60}")
        print(f"FETCHING FORECASTS: {start_date} to {end_date}")
        print(f"Location: ({self.lat}, {self.lon})")
        print(f"{'='*60}\n")

        results = {}

        for provider in self.providers:
            provider_name = provider.get_provider_name()
            print(f"\n--- {provider_name} ---")

            df = provider.fetch_forecast(start_date, end_date)

            if df is not None and not df.empty:
                results[provider_name] = df
                print(f"✓ {provider_name}: Retrieved {len(df)} records")
            else:
                print(f"✗ {provider_name}: No data retrieved")

        print(f"\n{'='*60}")
        print(f"SUMMARY: Successfully fetched from {len(results)}/{len(self.providers)} providers")
        print(f"{'='*60}\n")

        # Merge all providers into single DataFrame
        if not results:
            return pd.DataFrame()

        combined_df = None

        # Start with OpenMeteo data if available
        if 'OpenMeteo' in results:
            combined_df = results['OpenMeteo'].copy()

        # Merge NWS data if available
        if 'NWS' in results:
            nws_df = results['NWS'][['datetime', 'nws_temp']].copy()
            if combined_df is not None:
                combined_df = pd.merge(combined_df, nws_df, on='datetime', how='outer')
            else:
                combined_df = nws_df

        # Recalculate ensemble statistics including NWS
        if combined_df is not None:
            temp_cols = [col for col in combined_df.columns if col.endswith('_temp')]
            if temp_cols:
                combined_df['ensemble_temp_mean'] = combined_df[temp_cols].mean(axis=1)
                combined_df['ensemble_temp_std'] = combined_df[temp_cols].std(axis=1)

            # Reorder columns to place nws_temp before ensemble stats
            desired_order = ['datetime', 'gfs_hrrr_temp', 'ncep_nbm_conus_temp', 'gfs_seamless_temp', 'nws_temp', 'ensemble_temp_mean', 'ensemble_temp_std']
            # Only include columns that exist in the dataframe
            column_order = [col for col in desired_order if col in combined_df.columns]
            # Add any additional columns that aren't in desired_order
            remaining_cols = [col for col in combined_df.columns if col not in column_order]
            combined_df = combined_df[column_order + remaining_cols]

        return combined_df

    def fetch_openmeteo_only(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        Convenience method to fetch only OpenMeteo forecasts

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with OpenMeteo forecast data
        """
        provider = OpenMeteoProvider(self.lat, self.lon)
        return provider.fetch_forecast(start_date, end_date)

    def fetch_nws_only(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        Convenience method to fetch only NWS forecasts

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with NWS forecast data
        """
        provider = NWSProvider(self.lat, self.lon)
        return provider.fetch_forecast(start_date, end_date)

    def save_forecasts(self, forecasts_df: pd.DataFrame, output_dir: str = 'forecast_data') -> str:
        """
        Save combined forecast dataframe to CSV file

        Args:
            forecasts_df: Combined DataFrame from fetch_all_forecasts
            output_dir: Directory to save CSV files (default: 'forecast_data')

        Returns:
            Path to saved CSV file

        Saves:
            - forecast_data/combined_forecast_YYYY-MM-DD_HH-MM-SS.csv
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Generate timestamp for filename
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

        if forecasts_df is not None and not forecasts_df.empty:
            # Create filename
            filename = f"combined_forecast_{timestamp}.csv"
            filepath = os.path.join(output_dir, filename)

            # Save to CSV
            forecasts_df.to_csv(filepath, index=False)
            print(f"✓ Saved combined forecast data to: {filepath}")
            print(f"  Rows: {len(forecasts_df)}, Columns: {len(forecasts_df.columns)}")

            print(f"\n{'='*60}")
            print(f"File saved successfully")
            print(f"{'='*60}\n")

            return filepath
        else:
            print("✗ No data to save")
            return None


# Example usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate new NWS observations to running CSV file"
    )
    parser.add_argument(
        '--startdate',
        type=str,
        default=datetime.now().strftime('%Y-%m-%d'),
        help='start date'
    )
    parser.add_argument(
        '--enddate',
        type=str,
        default=datetime.now().strftime('%Y-%m-%d'),
        help='end date'
    )

    args = parser.parse_args()
    
    # Denver International Airport Coords lat=39.8561, lon=-104.6737
    collector = ForecastCollector(lat=39.8561, lon=-104.6737)

    forecasts_df = collector.fetch_all_forecasts(
        start_date=args.startdate,
        end_date=args.enddate
    )

    # Display results
    if not forecasts_df.empty:
        print(f"\nCombined Forecast Data Preview:")
        print(forecasts_df.head())
        print(f"Shape: {forecasts_df.shape}")

        # Save forecasts to CSV file
        print("\n" + "="*60)
        print("SAVING FORECASTS TO CSV")
        print("="*60 + "\n")
        collector.save_forecasts(forecasts_df)
    else:
        print("No forecast data retrieved")
