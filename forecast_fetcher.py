"""
Module for fetching and managing NOAA weather forecast data.
"""
import requests
from datetime import datetime, timedelta


class ForecastManager:
    """Manages fetching and caching of NOAA forecast data."""

    def __init__(self, station_lat=39.8561, station_lon=-104.6737, station_id="KDEN"):
        """
        Initialize forecast manager.

        Args:
            station_lat: Latitude of the station (KDEN default)
            station_lon: Longitude of the station (KDEN default)
            station_id: NWS station identifier (KDEN for Denver International)
        """
        self.station_lat = station_lat
        self.station_lon = station_lon
        self.station_id = station_id
        self.forecast_data = {}
        self.last_fetch_time = None
        self.refresh_interval_hours = 2

    def fetch_forecast(self):
        """
        Fetch hourly forecast data from NOAA weather.gov API.

        Returns:
            dict: Mapping of datetime to forecast temperature in Fahrenheit
        """
        try:
            # Step 1: Get the forecast grid endpoint for this location
            points_url = f"https://api.weather.gov/points/{self.station_lat},{self.station_lon}"
            points_response = requests.get(points_url)
            points_response.raise_for_status()
            points_data = points_response.json()

            # Step 2: Get the hourly forecast URL
            forecast_hourly_url = points_data['properties']['forecastHourly']

            # Step 3: Fetch hourly forecast
            forecast_response = requests.get(forecast_hourly_url)
            forecast_response.raise_for_status()
            forecast_data = forecast_response.json()

            # Step 4: Parse forecast periods
            forecast_dict = {}
            for period in forecast_data['properties']['periods']:
                # Parse the start time
                start_time_str = period['startTime']
                # Format: 2025-11-26T12:00:00-07:00
                start_time = datetime.fromisoformat(start_time_str.replace('-07:00', ''))

                # Get temperature
                temp_f = period['temperature']

                forecast_dict[start_time] = temp_f

            # Update cache
            self.forecast_data = forecast_dict
            self.last_fetch_time = datetime.now()

            print(f"\n{'='*80}")
            print(f"✓ Fetched forecast data: {len(forecast_dict)} hourly periods")
            print(f"{'='*80}\n")

            return forecast_dict

        except Exception as e:
            print(f"⚠ Error fetching forecast: {e}")
            return {}

    def get_forecast(self, observation_time_mst):
        """
        Get forecast temperature for a given observation time.
        Uses previous hour for 0-30 mins, next hour for 35-60 mins.

        Args:
            observation_time_mst: datetime object in MST

        Returns:
            float or None: Forecasted temperature in Fahrenheit
        """
        # Check if we need to refresh forecast data
        if self.needs_refresh():
            self.fetch_forecast()

        if not self.forecast_data:
            return None

        # Determine which forecast hour to use
        minute = observation_time_mst.minute

        if 0 <= minute <= 30:
            # Use previous hour's forecast
            forecast_hour = observation_time_mst.replace(minute=0, second=0, microsecond=0)
        else:  # 35-60 minutes
            # Use next hour's forecast
            forecast_hour = (observation_time_mst + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)

        # Look up forecast
        return self.forecast_data.get(forecast_hour)

    def needs_refresh(self):
        """Check if forecast data needs to be refreshed."""
        if self.last_fetch_time is None:
            return True

        elapsed = datetime.now() - self.last_fetch_time
        return elapsed > timedelta(hours=self.refresh_interval_hours)

    def print_forecast_summary(self):
        """Print a summary of current forecast data."""
        if not self.forecast_data:
            print("No forecast data available")
            return

        print(f"\n{'='*80}")
        print("⏰ Hourly Temperature Forecast (MST):")
        print("─" * 80)

        sorted_times = sorted(self.forecast_data.keys())
        for dt in sorted_times[:24]:  # Show next 24 hours
            temp = self.forecast_data[dt]
            print(f"  {dt.strftime('%Y-%m-%d %I:%M %p MST')}: {temp:.1f}°F")

        print("=" * 80 + "\n")

    def get_current_observation(self):
        """
        Get current weather observation from NWS station.

        Returns:
            dict: Observation data with keys:
                - temperature_f: Current temperature in Fahrenheit
                - timestamp: Observation timestamp as datetime
                - raw_data: Full observation response
            Returns None if observation fetch fails
        """
        try:
            # Fetch latest observation from station
            obs_url = f"https://api.weather.gov/stations/{self.station_id}/observations/latest"
            response = requests.get(obs_url)
            response.raise_for_status()
            data = response.json()

            # Extract temperature (in Celsius, need to convert)
            properties = data.get('properties', {})
            temp_c = properties.get('temperature', {}).get('value')

            if temp_c is None:
                return None

            # Convert to Fahrenheit
            temp_f = (temp_c * 9/5) + 32

            # Extract timestamp
            timestamp_str = properties.get('timestamp')
            timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00')) if timestamp_str else None

            return {
                'temperature_f': temp_f,
                'timestamp': timestamp,
                'raw_data': data
            }

        except Exception as e:
            print(f"⚠ Error fetching observation: {e}")
            return None
