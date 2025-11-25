"""
Weather Forecast Sources Module

Fetch expert weather forecasts from multiple sources/APIs.
This module provides a modular framework to integrate various weather APIs.
"""

import requests
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod
import pytz


class WeatherForecastSource(ABC):
    """Base class for weather forecast sources."""

    def __init__(self, name: str):
        """
        Initialize weather source.

        Args:
            name: Display name for this weather source
        """
        self.name = name

    @abstractmethod
    def fetch_forecast(self, target_date: str) -> Dict:
        """
        Fetch forecast for a specific date.

        Args:
            target_date: Date in YYYY-MM-DD format

        Returns:
            Dictionary with forecast data
        """
        pass

    @abstractmethod
    def get_max_temperature(self, forecast_data: Dict, target_date: str) -> Optional[float]:
        """
        Extract max temperature for target date from forecast data.

        Args:
            forecast_data: Raw forecast data
            target_date: Date in YYYY-MM-DD format

        Returns:
            Max temperature in Fahrenheit, or None if not found
        """
        pass

    @abstractmethod
    def get_hourly_temperatures(self, forecast_data: Dict, target_date: str) -> List[Dict]:
        """
        Extract hourly temperature forecast for target date.

        Args:
            forecast_data: Raw forecast data
            target_date: Date in YYYY-MM-DD format

        Returns:
            List of dicts with 'time' and 'temperature' (in Fahrenheit)
        """
        pass


class NOAAWeatherGovSource(WeatherForecastSource):
    """NOAA Weather.gov API forecast source."""

    def __init__(self, grid_id: str = "BOU", grid_x: int = 74, grid_y: int = 66):
        """
        Initialize NOAA Weather.gov source.

        Args:
            grid_id: NOAA grid ID (e.g., "BOU" for Boulder)
            grid_x: Grid X coordinate
            grid_y: Grid Y coordinate
        """
        super().__init__(name="NOAA Weather.gov")
        self.grid_id = grid_id
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.api_url = f"https://api.weather.gov/gridpoints/{grid_id}/{grid_x},{grid_y}"
        self.denver_tz = pytz.timezone('America/Denver')

    def fetch_forecast(self, target_date: str) -> Dict:
        """
        Fetch forecast from NOAA Weather.gov API.

        Args:
            target_date: Date in YYYY-MM-DD format

        Returns:
            Dictionary with forecast data
        """
        try:
            headers = {
                'User-Agent': 'Weather Prediction Script (contact: user@example.com)'
            }
            response = requests.get(self.api_url, headers=headers, timeout=10)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"⚠ Error fetching from {self.name}: {e}")
            return {}

    def celsius_to_fahrenheit(self, celsius: float) -> float:
        """Convert Celsius to Fahrenheit."""
        return (celsius * 9/5) + 32

    def parse_iso_timestamp(self, timestamp: str) -> datetime:
        """
        Parse ISO 8601 timestamp and convert to Denver timezone.

        Args:
            timestamp: ISO 8601 timestamp string

        Returns:
            datetime object in Denver timezone
        """
        # Parse the timestamp (handles +00:00 and Z formats)
        dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        # Convert to Denver timezone
        return dt.astimezone(self.denver_tz)

    def get_max_temperature(self, forecast_data: Dict, target_date: str) -> Optional[float]:
        """
        Extract max temperature for target date from NOAA forecast.

        Args:
            forecast_data: Raw NOAA API response
            target_date: Date in YYYY-MM-DD format

        Returns:
            Max temperature in Fahrenheit, or None if not found
        """
        if not forecast_data or 'properties' not in forecast_data:
            return None

        max_temp_data = forecast_data.get('properties', {}).get('maxTemperature', {})
        values = max_temp_data.get('values', [])

        target_dt = datetime.strptime(target_date, '%Y-%m-%d').date()

        for entry in values:
            valid_time = entry.get('validTime', '')
            if not valid_time:
                continue

            # Parse the validTime (format: "2025-11-25T14:00:00+00:00/PT13H")
            timestamp = valid_time.split('/')[0]
            entry_dt = self.parse_iso_timestamp(timestamp)

            # Check if this entry is for our target date
            if entry_dt.date() == target_dt:
                celsius_temp = entry.get('value')
                if celsius_temp is not None:
                    return self.celsius_to_fahrenheit(celsius_temp)

        return None

    def get_hourly_temperatures(self, forecast_data: Dict, target_date: str) -> List[Dict]:
        """
        Extract hourly temperature forecast for target date.

        Args:
            forecast_data: Raw NOAA API response
            target_date: Date in YYYY-MM-DD format

        Returns:
            List of dicts with 'time' and 'temperature' (in Fahrenheit)
        """
        if not forecast_data or 'properties' not in forecast_data:
            return []

        temp_data = forecast_data.get('properties', {}).get('temperature', {})
        values = temp_data.get('values', [])

        target_dt = datetime.strptime(target_date, '%Y-%m-%d').date()
        hourly_temps = []

        for entry in values:
            valid_time = entry.get('validTime', '')
            if not valid_time:
                continue

            # Parse validTime format: "2025-11-25T14:00:00+00:00/PT1H"
            timestamp = valid_time.split('/')[0]
            duration = valid_time.split('/')[1] if '/' in valid_time else 'PT1H'

            entry_dt = self.parse_iso_timestamp(timestamp)

            # Check if this entry is for our target date
            if entry_dt.date() == target_dt:
                celsius_temp = entry.get('value')
                if celsius_temp is not None:
                    hourly_temps.append({
                        'time': entry_dt.strftime('%Y-%m-%d %I:%M %p %Z'),
                        'temperature': self.celsius_to_fahrenheit(celsius_temp),
                        'duration': duration,
                        'datetime': entry_dt  # Store datetime for proper sorting
                    })

        # Sort by actual datetime object for chronological order
        return sorted(hourly_temps, key=lambda x: x['datetime'])


class WeatherForecastAggregator:
    """Aggregate forecasts from multiple weather sources."""

    def __init__(self):
        """Initialize aggregator with weather sources."""
        self.sources: List[WeatherForecastSource] = []

        # Add default sources
        self._add_default_sources()

    def _add_default_sources(self):
        """Add default weather forecast sources."""
        # NOAA Weather.gov for Denver area
        self.add_source(NOAAWeatherGovSource(grid_id="BOU", grid_x=74, grid_y=66))

    def add_source(self, source: WeatherForecastSource):
        """
        Add a weather forecast source.

        Args:
            source: WeatherForecastSource instance
        """
        self.sources.append(source)

    def get_all_forecasts(self, target_date: str) -> Dict[str, Dict]:
        """
        Get forecasts from all sources for a specific date.

        Args:
            target_date: Date in YYYY-MM-DD format

        Returns:
            Dictionary mapping source names to forecast results
        """
        forecasts = {}

        for source in self.sources:
            print(f"\n📡 Fetching forecast from {source.name}...")

            try:
                # Fetch raw forecast data
                forecast_data = source.fetch_forecast(target_date)

                # Extract max temperature
                max_temp = source.get_max_temperature(forecast_data, target_date)

                # Extract hourly temperatures
                hourly_temps = source.get_hourly_temperatures(forecast_data, target_date)

                forecasts[source.name] = {
                    'max_temperature': max_temp,
                    'hourly_temperatures': hourly_temps,
                    'raw_data': forecast_data
                }

            except Exception as e:
                print(f"⚠ Error processing forecast from {source.name}: {e}")
                forecasts[source.name] = {
                    'max_temperature': None,
                    'hourly_temperatures': [],
                    'error': str(e)
                }

        return forecasts

    def print_forecast_summary(self, target_date: str, forecasts: Dict[str, Dict]):
        """
        Print a formatted summary of all forecasts.

        Args:
            target_date: Date in YYYY-MM-DD format
            forecasts: Dictionary of forecasts from get_all_forecasts()
        """
        print("\n" + "="*70)
        print(f"EXPERT WEATHER FORECASTS FOR {target_date}")
        print("="*70)

        for source_name, forecast in forecasts.items():
            print(f"\n{'─'*70}")
            print(f"📍 Source: {source_name}")
            print(f"{'─'*70}")

            # Max temperature
            max_temp = forecast.get('max_temperature')
            if max_temp is not None:
                print(f"🌡️  Max Temperature: {max_temp:.2f}°F")
            else:
                error = forecast.get('error', 'No data available')
                print(f"⚠️  Max Temperature: Not available ({error})")

            # Hourly temperatures
            hourly_temps = forecast.get('hourly_temperatures', [])
            if hourly_temps:
                print(f"\n⏰ Hourly Temperature Forecast (Denver Time):")
                print(f"{'─'*70}")
                for temp_entry in hourly_temps:
                    time_str = temp_entry['time']
                    temp = temp_entry['temperature']
                    print(f"  {time_str}: {temp:.2f}°F")
            else:
                print(f"\n⏰ Hourly Forecast: Not available")

        print("\n" + "="*70)


# Example usage
if __name__ == "__main__":
    # Example: Get forecasts for a specific date
    import argparse

    parser = argparse.ArgumentParser(description="Fetch and print expert weather forecasts for a specific date.")
    parser.add_argument("--date", type=str, required=True, help="Target date in YYYY-MM-DD format")
    args = parser.parse_args()
    target_date = args.date

    aggregator = WeatherForecastAggregator()
    forecasts = aggregator.get_all_forecasts(target_date)
    aggregator.print_forecast_summary(target_date, forecasts)
