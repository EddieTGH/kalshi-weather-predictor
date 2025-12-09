"""
Service for fetching live weather data from NWS API.
"""
import os
import importlib.util
from typing import Optional, Dict, Any
from datetime import datetime

# Import forecast_fetcher from project root without polluting sys.path
_forecast_fetcher_path = os.path.join(
    os.path.dirname(__file__), "../../../../additional_scripts", "forecast_fetcher.py"
)
_spec = importlib.util.spec_from_file_location("forecast_fetcher", _forecast_fetcher_path)
_forecast_fetcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_forecast_fetcher)
ForecastManager = _forecast_fetcher.ForecastManager
from utils.cache import cache
from config import settings


class NWSService:
    """Service for interacting with NWS weather API."""

    def __init__(self):
        """Initialize NWS service with ForecastManager."""
        # Denver International Airport
        self.forecast_manager = ForecastManager(
            station_lat=39.8561,
            station_lon=-104.6737,
            station_id="KDEN"
        )

    def get_current_observation(self) -> Optional[Dict[str, Any]]:
        """
        Get current weather observation from NWS.

        Returns cached data if available (60s TTL).

        Returns:
            Dictionary with:
                - temperature_f: Current temperature in Fahrenheit
                - timestamp: Observation timestamp
                - iso_time: ISO formatted timestamp
                - station: Station ID (KDEN)
        """
        cache_key = "nws_current_observation"

        # Try cache first
        cached_data = cache.get(cache_key)
        if cached_data is not None:
            return cached_data

        # Fetch from NWS API
        try:
            observation = self.forecast_manager.get_current_observation()

            if not observation:
                return None

            # Format response
            response_data = {
                "temperature_f": observation.get("temperature_f"),
                "timestamp": observation.get("timestamp").timestamp() if observation.get("timestamp") else None,
                "iso_time": observation.get("timestamp").isoformat() if observation.get("timestamp") else None,
                "station": "KDEN"
            }

            # Cache for 60 seconds
            cache.set(cache_key, response_data, ttl=settings.NWS_CACHE_TTL)

            return response_data

        except Exception as e:
            print(f"Error fetching NWS observation: {e}")
            return None


# Global NWS service instance
nws_service = NWSService()
