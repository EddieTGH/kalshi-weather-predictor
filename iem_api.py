"""
IEM (Iowa Environmental Mesonet) API Client
Fetches historical ASOS time series data for KDEN (Denver International Airport)
"""
import pandas as pd
import requests
from datetime import datetime, timedelta
from io import StringIO
from typing import Optional, List
import time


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
            df_chunk = self.fetch_observations(
                start_date=chunk_start_str,
                end_date=chunk_end_str,
                include_hourly=True,
                include_5min=True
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
    end_date = datetime.now()
    start_date = end_date - timedelta(days=7)

    df_week = iem.fetch_observations(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d")
    )

    if df_week is not None:
        print("\nSample observations (first 10):")
        print(df_week[['valid', 'tmpf', 'dwpf', 'relh', 'sknt']].head(10))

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
