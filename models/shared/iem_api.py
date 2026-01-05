"""
IEM (Iowa Environmental Mesonet) API Client
Fetches historical ASOS time series data for KDEN (Denver International Airport)
Also includes NWS API for recent observations (<28 hours)
"""
import pandas as pd
import requests
from datetime import datetime, timedelta
from io import StringIO
from typing import Optional, List
import time
import json
import pytz


class IEMDataAPI:
    """
    Client for fetching ASOS/METAR data from Iowa Environmental Mesonet.
    Provides access to historical sub-hourly weather observations for KDEN.
    """

    def __init__(self, station_id: str = "KDEN"):
        """
        Initialize IEM API client.

        Args:
            station_id: ICAO station identifier (default: KDEN for Denver)
        """
        self.station_id = station_id
        self.base_url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
        self.oneminute_url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos1min.py"
        self.nws_url = f"https://api.weather.gov/stations/{station_id}/observations"

    def fetch_observations(
        self,
        start_date: str,
        end_date: str,
        include_hourly: bool = True,
        include_5min: bool = True,
        timezone: str = "America/Denver"
    ) -> Optional[pd.DataFrame]:
        """
        Fetch ASOS observations for KDEN within date range.

        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            include_hourly: Include routine hourly observations (report_type=1)
            include_5min: Include special 5-minute observations (report_type=2)
            timezone: Timezone for timestamps (default: America/Denver for MST/MDT)

        Returns:
            DataFrame with columns:
                - valid: Timestamp of observation (datetime)
                - tmpf: Temperature (°F)
                - dwpf: Dewpoint (°F)
                - relh: Relative humidity (%)
                - drct: Wind direction (degrees)
                - sknt: Wind speed (knots)
                - alti: Altimeter (inches)
                - p01i: 1-hour precipitation (inches)
                - vsby: Visibility (miles)
                - skyc1, skyc2, skyc3, skyc4: Sky cover layers
                - metar: Raw METAR string
        """
        # Parse dates
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        # Determine which report types to include
        report_types = []
        if include_hourly:
            report_types.append('1')  # Routine hourly
        if include_5min:
            report_types.append('2')  # Special (5-minute, triggered)

        if not report_types:
            raise ValueError("Must include at least one report type (hourly or 5-minute)")

        # Build request parameters
        params = {
            'station': self.station_id,
            'data': 'tmpf,dwpf,relh,drct,sknt,alti,p01i,vsby,skyc1,skyc2,skyc3,skyc4,metar',
            'year1': start.year,
            'month1': start.month,
            'day1': start.day,
            'year2': end.year,
            'month2': end.month,
            'day2': end.day,
            'tz': timezone,
            'format': 'onlycomma',  # CSV without metadata
            'latlon': 'no',
            'missing': 'M',  # Use 'M' for missing values
            'trace': 'T',  # Use 'T' for trace precipitation
            'direct': 'no',  # Don't send direct download
        }

        # Add report types to URL (can't use params dict for multiple values)
        url = self.base_url + '?' + '&'.join([f'{k}={v}' for k, v in params.items()])
        for rt in report_types:
            url += f'&report_type={rt}'

        print(f"Fetching KDEN observations from {start_date} to {end_date}...")
        print(f"  Include hourly: {include_hourly}")
        print(f"  Include 5-minute: {include_5min}")

        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()

            # Parse CSV response
            df = pd.read_csv(StringIO(response.text))

            # Convert timestamp to datetime
            df['valid'] = pd.to_datetime(df['valid'])

            # Replace 'M' (missing) and 'T' (trace) with NaN and 0 respectively
            for col in df.columns:
                if col != 'valid' and col != 'metar':
                    df[col] = df[col].replace('M', pd.NA)
                    df[col] = df[col].replace('T', 0.0)  # Trace precipitation -> 0

            # Convert numeric columns to float
            numeric_cols = ['tmpf', 'dwpf', 'relh', 'drct', 'sknt', 'alti', 'p01i', 'vsby']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

            print(f"✓ Retrieved {len(df)} observations")

            return df

        except requests.exceptions.RequestException as e:
            print(f"✗ Error fetching data: {e}")
            return None

    def fetch_oneminute_observations(
        self,
        start_date: str,
        end_date: str,
        sample_interval: str = "5min",
        timezone: str = "America/Denver"
    ) -> Optional[pd.DataFrame]:
        """
        Fetch 1-minute ASOS observations (with ~24hr delay) at specified sampling interval.
        This provides complete sub-hourly data unlike the METAR API.

        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            sample_interval: Sampling interval (1min, 5min, 10min, 1hour, etc.)
            timezone: Timezone for timestamps (default: America/Denver for MST/MDT)

        Returns:
            DataFrame with columns:
                - valid: Timestamp of observation (datetime)
                - tmpf: Temperature (°F)
                - dwpf: Dewpoint (°F)
                - sknt: Wind speed (knots)
                - drct: Wind direction (degrees)
                - And other available variables
        """
        # Parse dates
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        # Build request parameters (match working curl format exactly)
        params = [
            ('station', self.station_id.replace('K', '')),  # 1-min API uses 3-letter code (DEN not KDEN)
            ('vars', 'tmpf'),
            ('year1', start.year),
            ('month1', start.month),
            ('day1', start.day),
            ('hour1', 0),
            ('minute1', 0),
            ('year2', end.year),
            ('month2', end.month),
            ('day2', end.day),
            ('hour2', 23),
            ('minute2', 59),
            ('tz', timezone),
            ('what', 'download'),
            ('sample', sample_interval)
        ]

        # Build URL
        url = self.oneminute_url + '?' + '&'.join([f'{k}={v}' for k, v in params])

        print(f"Fetching 1-minute ASOS data (sampled at {sample_interval}) from {start_date} to {end_date}...")
        print(f"  Note: 1-minute data has ~24hr availability delay")

        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()

            # Parse CSV response
            df = pd.read_csv(StringIO(response.text))

            if df.empty:
                print(f"✗ No 1-minute data available for this period")
                return None

            # Find the timestamp column (varies by timezone parameter)
            time_col = [col for col in df.columns if 'valid' in col.lower()]
            if time_col:
                time_col = time_col[0]
                df['valid'] = pd.to_datetime(df[time_col])
                if time_col != 'valid':
                    df = df.drop(columns=[time_col])
            else:
                print(f"✗ Error: No timestamp column found in response")
                return None

            # Convert numeric columns
            numeric_cols = ['tmpf', 'dwpf', 'sknt', 'drct', 'relh', 'vsby', 'sped', 'gust_sknt']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

            print(f"✓ Retrieved {len(df)} observations at {sample_interval} intervals")

            return df

        except requests.exceptions.RequestException as e:
            print(f"✗ Error fetching 1-minute data: {e}")
            return None

    def fetch_madis_observations(
        self,
        start_date: str,
        end_date: str,
        timezone: str = "America/Denver"
    ) -> Optional[pd.DataFrame]:
        """
        Fetch MADIS 5-minute observations for recent data (<24 hours old).

        MADIS data transmits temperatures in whole degrees Celsius, which IEM normally
        stores as missing. This method requests Celsius temperatures and converts them
        to Fahrenheit to work around this limitation.

        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            timezone: Timezone for timestamps (default: America/Denver)

        Returns:
            DataFrame with 5-minute observations including temperature
        """
        # Parse dates
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        # Request Celsius temperature instead of Fahrenheit to work around MADIS limitation
        params = {
            'station': self.station_id,
            'data': 'tmpc,dwpc,relh,drct,sknt,alti,p01i,vsby,skyc1,skyc2,skyc3,skyc4,metar',
            'year1': start.year,
            'month1': start.month,
            'day1': start.day,
            'year2': end.year,
            'month2': end.month,
            'day2': end.day,
            'tz': timezone,
            'format': 'onlycomma',
            'latlon': 'no',
            'missing': 'M',
            'trace': 'T',
            'direct': 'no',
        }

        # Use only report_type=3 for MADIS 5-minute data
        url = self.base_url + '?' + '&'.join([f'{k}={v}' for k, v in params.items()])
        url += '&report_type=3'

        print(f"Fetching MADIS 5-minute observations from {start_date} to {end_date}...")
        print(f"  Requesting Celsius temps to work around MADIS limitation")

        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()

            # Parse CSV response
            df = pd.read_csv(StringIO(response.text))

            if df.empty:
                print(f"✗ No MADIS data available")
                return None

            # Convert timestamp to datetime
            df['valid'] = pd.to_datetime(df['valid'])

            # Replace 'M' (missing) and 'T' (trace) with NaN and 0 respectively
            for col in df.columns:
                if col != 'valid' and col != 'metar':
                    df[col] = df[col].replace('M', pd.NA)
                    df[col] = df[col].replace('T', 0.0)

            # Convert Celsius to Fahrenheit
            if 'tmpc' in df.columns:
                df['tmpc'] = pd.to_numeric(df['tmpc'], errors='coerce')
                df['tmpf'] = df['tmpc'] * 9/5 + 32  # Convert C to F
                print(f"  ✓ Converted {df['tmpf'].notna().sum()} temperature values from Celsius to Fahrenheit")
            else:
                print(f"  ✗ Warning: No temperature data in response")
                df['tmpf'] = pd.NA

            # Convert dewpoint Celsius to Fahrenheit
            if 'dwpc' in df.columns:
                df['dwpc'] = pd.to_numeric(df['dwpc'], errors='coerce')
                df['dwpf'] = df['dwpc'] * 9/5 + 32

            # Convert other numeric columns
            numeric_cols = ['relh', 'drct', 'sknt', 'alti', 'p01i', 'vsby']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

            print(f"✓ Retrieved {len(df)} MADIS observations")

            return df

        except requests.exceptions.RequestException as e:
            print(f"✗ Error fetching MADIS data: {e}")
            return None

    def fetch_nws_observations(
        self,
        limit: int = 400,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> Optional[pd.DataFrame]:
        """
        Fetch recent observations from NWS API.

        NWS provides observations for approximately the last 28 hours with both
        5-minute intervals and hourly METAR reports.

        Args:
            limit: Maximum number of observations to retrieve (default: 400)
            start_time: Optional start time filter
            end_time: Optional end time filter

        Returns:
            DataFrame with observations including:
                - valid: Timestamp (datetime)
                - tmpf: Temperature (°F)
                - dwpf: Dewpoint (°F)
                - sknt: Wind speed (knots)
                - drct: Wind direction (degrees)
        """
        print(f"Fetching NWS observations (last ~28 hours, limit={limit})...")

        try:
            # Request observations from NWS
            params = {'limit': limit}
            response = requests.get(self.nws_url, params=params, timeout=60)
            response.raise_for_status()

            data = response.json()

            if 'features' not in data or not data['features']:
                print(f"✗ No NWS observations available")
                return None

            # Parse observations
            observations = []
            for feature in data['features']:
                props = feature['properties']

                # Extract timestamp
                timestamp = pd.to_datetime(props['timestamp'])

                # Extract temperature (convert from Celsius to Fahrenheit)
                temp_c = props.get('temperature', {}).get('value')
                temp_f = temp_c * 9/5 + 32 if temp_c is not None else None

                # Extract dewpoint (convert from Celsius to Fahrenheit)
                dwpt_c = props.get('dewpoint', {}).get('value')
                dwpt_f = dwpt_c * 9/5 + 32 if dwpt_c is not None else None

                # Extract wind speed (convert from km/h to knots)
                wind_kmh = props.get('windSpeed', {}).get('value')
                wind_kts = wind_kmh * 0.539957 if wind_kmh is not None else None

                # Extract wind direction
                wind_dir = props.get('windDirection', {}).get('value')

                # Extract relative humidity
                relh = props.get('relativeHumidity', {}).get('value')

                observations.append({
                    'valid': timestamp,
                    'tmpf': temp_f,
                    'dwpf': dwpt_f,
                    'sknt': wind_kts,
                    'drct': wind_dir,
                    'relh': relh
                })

            df = pd.DataFrame(observations)

            # Convert to Denver timezone and make timezone-naive for consistency with other APIs
            df['valid'] = df['valid'].dt.tz_convert('America/Denver').dt.tz_localize(None)

            # Filter by time range if specified
            if start_time is not None:
                df = df[df['valid'] >= start_time]
            if end_time is not None:
                df = df[df['valid'] <= end_time]

            # Sort by timestamp
            df = df.sort_values('valid').reset_index(drop=True)

            print(f"✓ Retrieved {len(df)} NWS observations")
            if not df.empty:
                print(f"  Time range: {df['valid'].min()} to {df['valid'].max()}")
                print(f"  Temperature values: {df['tmpf'].notna().sum()} available")

            return df

        except requests.exceptions.RequestException as e:
            print(f"✗ Error fetching NWS data: {e}")
            return None
        except (KeyError, json.JSONDecodeError) as e:
            print(f"✗ Error parsing NWS response: {e}")
            return None

    def fetch_multi_year(
        self,
        years: int = 3,
        end_date: Optional[str] = None,
        chunk_months: int = 3
    ) -> Optional[pd.DataFrame]:
        """
        Fetch multiple years of KDEN observations in chunks.
        IEM can handle large requests, but chunking helps avoid timeouts.

        Args:
            years: Number of years of data to fetch (default: 3)
            end_date: End date in 'YYYY-MM-DD' format (default: today)
            chunk_months: Fetch data in chunks of N months (default: 3)

        Returns:
            DataFrame with all observations
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        end_dt = pd.to_datetime(end_date)
        start_dt = end_dt - timedelta(days=years * 365)

        print(f"\nFetching {years} years of KDEN data...")
        print(f"Period: {start_dt.date()} to {end_dt.date()}")
        print(f"Strategy: Fetch in {chunk_months}-month chunks to avoid timeouts")
        print("=" * 70)

        all_data = []
        current_start = start_dt
        chunk_num = 1

        while current_start < end_dt:
            # Calculate chunk end (chunk_months later or end_date, whichever is earlier)
            current_end = min(
                current_start + pd.DateOffset(months=chunk_months),
                end_dt
            )

            chunk_start_str = current_start.strftime("%Y-%m-%d")
            chunk_end_str = current_end.strftime("%Y-%m-%d")

            print(f"\nChunk {chunk_num}: {chunk_start_str} to {chunk_end_str}")

            # Fetch chunk
            df_chunk = self.fetch_oneminute_observations(
                start_date=chunk_start_str,
                end_date=chunk_end_str
            )

            if df_chunk is not None and not df_chunk.empty:
                all_data.append(df_chunk)
                print(f"  ✓ Chunk {chunk_num}: {len(df_chunk)} observations")
            else:
                print(f"  ✗ Chunk {chunk_num}: No data retrieved")

            # Move to next chunk
            current_start = current_end
            chunk_num += 1

            # Brief pause to be nice to IEM servers
            time.sleep(0.5)

        if all_data:
            print("\n" + "=" * 70)
            combined_df = pd.concat(all_data, ignore_index=True)
            combined_df = combined_df.sort_values('valid').reset_index(drop=True)

            print(f"✓ Total observations retrieved: {len(combined_df):,}")
            print(f"  Date range: {combined_df['valid'].min()} to {combined_df['valid'].max()}")
            print(f"  Temperature range: {combined_df['tmpf'].min():.1f}°F to {combined_df['tmpf'].max():.1f}°F")

            return combined_df
        else:
            print("\n✗ No data retrieved")
            return None

    def identify_observation_type(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add column identifying observation type (hourly vs 5-minute).

        Heuristic:
        - Hourly observations typically occur at :53 minutes past the hour
        - 5-minute observations occur at :00, :05, :10, :15, etc.

        Args:
            df: DataFrame with 'valid' timestamp column

        Returns:
            DataFrame with added 'obs_type' column ('hourly' or '5-minute')
        """
        df = df.copy()

        # Extract minute from timestamp
        df['minute'] = df['valid'].dt.minute

        # Classify based on minute
        # Hourly: typically at :53 (but can vary slightly)
        df['obs_type'] = df['minute'].apply(
            lambda m: 'hourly' if 50 <= m <= 59 else '5-minute'
        )

        return df


# Example usage and testing
if __name__ == "__main__":
    print("IEM ASOS Data API - KDEN (Denver International Airport)")
    print("=" * 70)

    # Initialize client
    iem = IEMDataAPI(station_id="KDEN")

    # Test 1: Fetch last 7 days
    print("\nTest 1: Fetching last 7 days of observations...")
    end_date = datetime.now() - timedelta(days=10)
    start_date = datetime.now() - timedelta(days=11)

    df_week = iem.fetch_oneminute_observations(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d")
    )
#     df_week = iem.fetch_observations(
#         start_date=start_date.strftime("%Y-%m-%d"),
#         end_date=end_date.strftime("%Y-%m-%d")
# )
    
    # df_week = iem.fetch_madis_observations(
    #     start_date=start_date.strftime("%Y-%m-%d"),
    #     end_date=end_date.strftime("%Y-%m-%d")
    # )
    if df_week is not None:
        print(df_week.head(10))
    # if df_week is not None:
    #     print("\nSample observations (first 10):")
    #     with pd.option_context('display.max_rows', None, 'display.max_columns', None):
    #         print(df_week.head(300))

        # Identify observation types
        df_week = iem.identify_observation_type(df_week)
        print("\nObservation type distribution:")
        print(df_week['obs_type'].value_counts())

        # Show hourly observations
        hourly = df_week[df_week['obs_type'] == 'hourly']
        print(f"\nHourly observations (last 5):")
        print(hourly[['valid', 'tmpf', 'minute']].tail())

    # Test 2: Fetch multiple years (commented out by default to save time)
    # Uncomment to run full data collection
    print("\n" + "=" * 70)
    print("To fetch 3 years of data, uncomment the code below and run:")
    print("  df_full = iem.fetch_multi_year(years=3)")
    print("  df_full.to_csv('data/kden_timeseries_3yr.csv', index=False)")
