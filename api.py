import requests
import pandas as pd
import os
from dotenv import load_dotenv
from datetime import datetime, timedelta
from typing import Optional, List

# Load environment variables from .env file
load_dotenv()

# RECOMMENDED ADDITIONAL DATA TO COLLECT (if available from API):
# - Atmospheric pressure (barometric pressure) - strong indicator of weather systems
# - Dewpoint temperature - helps predict humidity and temperature regulation
# - Cloud cover percentage - affects heating/cooling
# - Wind direction (not just speed) - indicates fronts moving in/out
# - Relative humidity - affects perceived temperature
# For now, we proceed with: TMAX, TMIN, TAVG, SNOW, PRCP, AWND

class WeatherDataAPI():
    """
    API client for fetching historical weather data from NOAA NCDC.
    Designed to be flexible and fetch data over long time periods.
    """
    def __init__(
        self,
        station_id: str = "GHCND:USW00003017",  # Denver International Airport
        units: str = "standard"  # Fahrenheit
    ) -> None:
        """
        Initialize the Weather Data API client.

        Args:
            station_id: NOAA station identifier (default: Denver Intl Airport)
            units: 'standard' for Fahrenheit, 'metric' for Celsius
        """
        self.token = os.getenv("NCDC_TOKEN")
        self.base_url = os.getenv("BASE_URL")
        self.headers = {"token": self.token}
        self.station_id = station_id
        self.units = units
        self.limit = 1000  # Max records per request
    
    def _parse_response_to_df(self, response: requests.Response) -> Optional[pd.DataFrame]:
        """
        Parse API response to DataFrame.

        Args:
            response: HTTP response from NOAA API

        Returns:
            DataFrame with weather data or None if error/no data
        """
        if response.status_code == 200:
            data = response.json()
            if 'results' in data:
                df = pd.DataFrame(data['results'])
                if 'value' in df.columns and 'date' in df.columns:
                    print(f"Retrieved {len(df)} records.")
                return df
            else:
                print("No data found for these parameters.")
                return None
        else:
            print(f"Error: {response.status_code}, {response.text}")
            return None

    def fetch_data_range(
        self,
        start_date: str,
        end_date: str,
        datatypes: Optional[List[str]] = None
    ) -> Optional[pd.DataFrame]:
        """
        Fetch weather data for a specific date range.

        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            datatypes: List of data types to fetch.
                      Default: ['TMAX', 'TMIN', 'TAVG', 'SNOW', 'PRCP', 'AWND']

        Returns:
            DataFrame with weather data
        """
        if datatypes is None:
            datatypes = ["TMAX", "TMIN", "TAVG", "SNOW", "PRCP", "AWND"]

        params = {
            "datasetid": "GHCND",
            "stationid": self.station_id,
            "startdate": start_date,
            "enddate": end_date,
            "datatypeid": datatypes,
            "units": self.units,
            "limit": self.limit
        }

        response = requests.get(self.base_url, headers=self.headers, params=params)
        return self._parse_response_to_df(response)

    def fetch_historical_data(
        self,
        years: int = 30,
        end_date: Optional[str] = None,
        chunk_days: int = 150
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical weather data for specified number of years.
        Handles pagination and chunking for large date ranges.

        The NOAA API has limits on the time range per request, so we fetch
        data in smaller chunks (default: 150 days) and combine them.

        Args:
            years: Number of years of historical data to fetch (default: 30)
            end_date: End date in 'YYYY-MM-DD' format (default: today)
            chunk_days: Number of days per API request (default: 150)
                       NOAA API typically limits to ~1 year but 150 days is safer

        Returns:
            DataFrame with all historical weather data
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        # Calculate start date
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_dt = end_dt - timedelta(days=years * 365)
        start_date = start_dt.strftime("%Y-%m-%d")

        total_days = (end_dt - start_dt).days
        num_chunks = (total_days // chunk_days) + 1

        print(f"Fetching {years} years of data from {start_date} to {end_date}...")
        print(f"Total days: {total_days}, will fetch in {num_chunks} chunks of ~{chunk_days} days")

        # Fetch data in chunks to avoid API limits
        all_data = []
        current_start = start_dt
        chunk_num = 1

        while current_start < end_dt:
            # Calculate chunk end date (chunk_days later or end_date, whichever is earlier)
            current_end = min(current_start + timedelta(days=chunk_days - 1), end_dt)

            chunk_start_str = current_start.strftime("%Y-%m-%d")
            chunk_end_str = current_end.strftime("%Y-%m-%d")

            print(f"Chunk {chunk_num}/{num_chunks}: Fetching {chunk_start_str} to {chunk_end_str}...")

            df_chunk = self.fetch_data_range(chunk_start_str, chunk_end_str)

            if df_chunk is not None and not df_chunk.empty:
                all_data.append(df_chunk)

            # Move to next chunk (start day after current_end)
            current_start = current_end + timedelta(days=1)
            chunk_num += 1

        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            print(f"\nTotal records fetched: {len(combined_df)}")
            return combined_df
        else:
            print("No data retrieved.")
            return None


# Running main
if __name__ == "__main__":
    # Example: Fetch 30 years of historical data
    api = WeatherDataAPI()
    historical_df = api.fetch_historical_data(years=1)

    if historical_df is not None:
        print("\nSample of retrieved data:")
        print(historical_df.head(20))