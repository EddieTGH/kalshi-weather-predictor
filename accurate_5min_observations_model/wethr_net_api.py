"""
Wethr.net API Client

Provides access to 5-minute temperature observations from wethr.net.
Based on the wethr.net API pattern used in the enhanced model.
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Optional
import time


class WethrNetAPI:
    """
    Client for fetching 5-minute observations from wethr.net

    Usage:
        api = WethrNetAPI(token, cookie, base_url)
        df = api.fetch_5min_observations('2025-01-20', '2025-01-25')
    """

    def __init__(self, csrf_token: str, cookie: str, base_url: str, station_code: str = "KDEN"):
        """
        Initialize wethr.net API client

        Args:
            csrf_token: X-CSRF-Token for authentication
            cookie: Cookie string for session auth
            base_url: Base URL for wethr.net API
            station_code: Weather station code (default: KDEN for Denver)
        """
        self.csrf_token = csrf_token
        self.cookie = cookie
        self.base_url = base_url
        self.station_code = station_code

    def fetch_5min_observations(
        self,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """
        Fetch 5-minute temperature observations from wethr.net

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format (inclusive)

        Returns:
            DataFrame with columns:
                - datetime: Timestamp in MST (local_time from API)
                - temperature_f: Temperature in Fahrenheit
                - cli_high_fahrenheit: Daily high indicator (may be null)
            Returns None if API call fails

        Notes:
            - Hourly observations include readings at :53 minutes (valid data)
            - Uses MST timezone (America/Denver)
            - Retries up to 3 times on failure
            - Rate limited to 0.5s between date requests
        """
        print(f"[WethrNet] Fetching observations from {start_date} to {end_date}")

        # Parse dates
        start_dt = datetime.strptime(start_date, '%Y-%m-%d').date()
        end_dt = datetime.strptime(end_date, '%Y-%m-%d').date()

        # Generate list of dates to fetch
        dates_to_fetch = []
        current_date = start_dt
        while current_date <= end_dt:
            dates_to_fetch.append(current_date.strftime('%Y-%m-%d'))
            current_date += timedelta(days=1)

        print(f"  Total dates to fetch: {len(dates_to_fetch)}")

        all_observations = []
        max_retries = 3

        for fetch_date in dates_to_fetch:
            # Retry logic for each date
            for attempt in range(max_retries):
                try:
                    params = {
                        'timezone': 'America/Denver',
                        'mode': 'nws',
                        'station': self.station_code,
                        'action': 'fetch_asos_data',
                        'date': fetch_date
                    }

                    headers = {
                        'X-Csrf-Token': self.csrf_token,
                        'User-Agent': 'Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 CrKey/1.54.250320',
                        'Referer': 'https://wethr.net/market/denver',
                        'Cookie': self.cookie,
                        'sec-fetch-site': 'same-origin'
                    }

                    # Make request
                    response = requests.get(self.base_url, params=params, headers=headers, timeout=30)
                    response.raise_for_status()
                    data = response.json()

                    # Parse observations
                    for obs in data:
                        all_observations.append({
                            'datetime': pd.to_datetime(obs['local_time']),
                            'temperature_f': obs['temperature_fahrenheit'],
                            'cli_high_fahrenheit': obs.get('cli_high_fahrenheit')
                        })

                    print(f"  ✓ {fetch_date}: Retrieved {len(data)} observations")

                    # Success - break retry loop
                    break

                except requests.exceptions.HTTPError as e:
                    if attempt < max_retries - 1:
                        print(f"  ⚠ {fetch_date}: HTTP error {e.response.status_code}, retrying...")
                        time.sleep(2 ** attempt)  # Exponential backoff
                    else:
                        print(f"  ✗ {fetch_date}: Failed after {max_retries} attempts - {e}")
                        return None

                except Exception as e:
                    if attempt < max_retries - 1:
                        print(f"  ⚠ {fetch_date}: Error {e}, retrying...")
                        time.sleep(2 ** attempt)
                    else:
                        print(f"  ✗ {fetch_date}: Failed after {max_retries} attempts - {e}")
                        return None

            # Rate limiting - be nice to wethr.net
            time.sleep(0.5)

        # Create DataFrame
        if not all_observations:
            print("  ✗ No observations retrieved")
            return None

        df = pd.DataFrame(all_observations)
        df = df.sort_values('datetime').reset_index(drop=True)

        print(f"  ✓ Total: {len(df)} observations across {len(dates_to_fetch)} days")
        return df

    def fetch_daily_high(self, date: str) -> Optional[float]:
        """
        Fetch confirmed daily high from wethr.net for a single date

        Args:
            date: Date in YYYY-MM-DD format

        Returns:
            Maximum cli_high_fahrenheit for the day, or None if not available

        Notes:
            - cli_high_fahrenheit is the official NWS daily high
            - Multiple observations may report the same daily high
            - This returns the max value reported across all observations
        """
        df = self.fetch_5min_observations(date, date)

        if df is None or df.empty:
            return None

        # Filter to non-null cli_high values
        cli_highs = df[df['cli_high_fahrenheit'].notna()]['cli_high_fahrenheit']

        if cli_highs.empty:
            return None

        return float(cli_highs.max())
