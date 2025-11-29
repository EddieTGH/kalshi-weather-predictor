"""
Kalshi API wrapper for weather markets.

Handles three types of temperature markets:
1. Lower tail: T < X
2. Range: X ≤ T < Y
3. Upper tail: T ≥ X
"""

import os
import re
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import requests
import json
from scipy.stats import norm


class KalshiAPI:
    """
    Wrapper for Kalshi API focused on weather markets.

    Documentation: https://trading-api.readme.io/reference/getting-started
    """

    def __init__(self, email: str = None, password: str = None, demo: bool = True):
        """
        Initialize Kalshi API client.

        Args:
            email: Kalshi account email
            password: Kalshi account password
            demo: Use demo environment (default True for testing)
        """
        self.base_url = "https://demo-api.kalshi.co/trade-api/v2" if demo else "https://api.elections.kalshi.com/trade-api/v2"

        # Get credentials from environment if not provided
        self.email = email or os.getenv('KALSHI_EMAIL')
        self.password = password or os.getenv('KALSHI_PASSWORD')

        self.token = None
        if self.email and self.password:
            self.login()
        else:
            print("⚠ Warning: No credentials provided. Read-only mode (public markets only)")

    def login(self):
        """Authenticate and get API token."""
        response = requests.post(
            f"{self.base_url}/login",
            json={
                "email": self.email,
                "password": self.password
            }
        )

        if response.status_code == 200:
            self.token = response.json()['token']
            print("✓ Logged in to Kalshi API")
        else:
            raise Exception(f"Login failed: {response.text}")

    def _get_headers(self):
        """Get headers with auth token."""
        headers = {'Content-Type': 'application/json'}
        if self.token:
            headers['Authorization'] = f'Bearer {self.token}'
        return headers

    def get_weather_markets(
        self,
        location: str = 'KDEN',
        date: Optional[str] = None,
        status: str = 'open'
    ) -> List[Dict]:
        """
        Get all temperature markets for a location and date.

        Args:
            location: Airport code (KDEN, KJFK, etc.)
            date: Date in YYYY-MM-DD format (None = today)
            status: 'open', 'closed', or 'all'

        Returns:
            List of market dicts with structure:
            {
                'ticker': 'KDEN-25NOV29-T8485',
                'title': 'Will KDEN max temp be 84-85°F on Nov 29?',
                'yes_price': 0.12,
                'no_price': 0.88,
                'volume': 1000,
                'open_interest': 5000,
                'close_time': '2025-11-29T23:59:59Z',
                'market_type': 'range',  # or 'lower_tail', 'upper_tail'
                'threshold_lower': 84,   # None for lower_tail markets
                'threshold_upper': 85,   # None for upper_tail markets
                ...
            }
        """
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')

        # Search for weather markets
        params = {
            'series_ticker': f'{location}',
            'status': status,
            'with_nested_markets': 'true'
        }

        response = requests.get(
            f"{self.base_url}/markets",
            headers=self._get_headers(),
            params=params
        )

        if response.status_code != 200:
            raise Exception(f"Failed to fetch markets: {response.text}")

        markets = response.json().get('markets', [])

        # Filter and parse temperature markets
        temp_markets = []
        for market in markets:
            # Only process temperature markets
            if 'temp' not in market.get('title', '').lower():
                continue

            # Extract thresholds
            threshold_info = self._parse_temperature_range(market)
            if threshold_info is not None:
                market.update(threshold_info)
                market['location'] = location
                temp_markets.append(market)

        return temp_markets

    def _parse_temperature_range(self, market: Dict) -> Optional[Dict]:
        """
        Parse temperature range from market ticker/title.

        Returns:
            {
                'market_type': 'range' | 'lower_tail' | 'upper_tail',
                'threshold_lower': float or None,
                'threshold_upper': float or None
            }

        Examples:
            'Will temp be 84-85°F?' → range, lower=84, upper=85
            'Will temp be ≥88°F?'   → upper_tail, lower=88, upper=None
            'Will temp be <84°F?'   → lower_tail, lower=None, upper=84
        """
        ticker = market.get('ticker', '')
        title = market.get('title', '').lower()

        # Try to parse from title (more reliable)

        # Pattern 1: Range (84-85, 84 to 85, between 84 and 85)
        range_patterns = [
            r'(\d+)\s*-\s*(\d+)\s*°?f',
            r'(\d+)\s+to\s+(\d+)\s*°?f',
            r'between\s+(\d+)\s+and\s+(\d+)\s*°?f',
        ]
        for pattern in range_patterns:
            match = re.search(pattern, title)
            if match:
                return {
                    'market_type': 'range',
                    'threshold_lower': float(match.group(1)),
                    'threshold_upper': float(match.group(2))
                }

        # Pattern 2: Upper tail (≥X, X or above, at least X)
        upper_patterns = [
            r'[≥>=]\s*(\d+)\s*°?f',
            r'(\d+)\s*°?f?\s+or\s+above',
            r'at\s+least\s+(\d+)\s*°?f',
        ]
        for pattern in upper_patterns:
            match = re.search(pattern, title)
            if match:
                return {
                    'market_type': 'upper_tail',
                    'threshold_lower': float(match.group(1)),
                    'threshold_upper': None
                }

        # Pattern 3: Lower tail (<X, below X, less than X)
        lower_patterns = [
            r'[<]\s*(\d+)\s*°?f',
            r'below\s+(\d+)\s*°?f',
            r'less\s+than\s+(\d+)\s*°?f',
        ]
        for pattern in lower_patterns:
            match = re.search(pattern, title)
            if match:
                return {
                    'market_type': 'lower_tail',
                    'threshold_lower': None,
                    'threshold_upper': float(match.group(1))
                }

        # Fallback: Try ticker (format like KDEN-T8485 for 84-85°F)
        ticker_match = re.search(r'-T(\d{2,4})', ticker)
        if ticker_match:
            digits = ticker_match.group(1)
            if len(digits) == 4:  # Range like T8485 = 84-85
                return {
                    'market_type': 'range',
                    'threshold_lower': float(digits[:2]),
                    'threshold_upper': float(digits[2:])
                }

        return None

    def calculate_ensemble_probability(
        self,
        mu: float,
        sigma: float,
        threshold_lower: Optional[float],
        threshold_upper: Optional[float]
    ) -> float:
        """
        Calculate P(event) using ensemble prediction.

        Args:
            mu: Ensemble mean prediction
            sigma: Ensemble standard deviation
            threshold_lower: Lower bound (None for T < upper markets)
            threshold_upper: Upper bound (None for T ≥ lower markets)

        Returns:
            Probability that temperature falls in the specified range

        Examples:
            # Range market: P(84 ≤ T < 85)
            calc_prob(87.2, 1.0, 84, 85) → 0.013

            # Upper tail: P(T ≥ 88)
            calc_prob(87.2, 1.0, 88, None) → 0.212

            # Lower tail: P(T < 84)
            calc_prob(87.2, 1.0, None, 84) → 0.001
        """
        if threshold_lower is None and threshold_upper is None:
            raise ValueError("At least one threshold must be specified")

        # Lower tail: T < upper
        if threshold_lower is None:
            return norm.cdf(threshold_upper, mu, sigma)

        # Upper tail: T ≥ lower
        if threshold_upper is None:
            return 1 - norm.cdf(threshold_lower, mu, sigma)

        # Range: lower ≤ T < upper
        p_above_lower = 1 - norm.cdf(threshold_lower, mu, sigma)
        p_above_upper = 1 - norm.cdf(threshold_upper, mu, sigma)
        return p_above_lower - p_above_upper

    def get_market_orderbook(self, ticker: str) -> Dict:
        """
        Get current orderbook for a market.

        Returns:
            {
                'yes': [{'price': 0.94, 'size': 100}, ...],
                'no': [{'price': 0.06, 'size': 50}, ...],
                'yes_bid': 0.94,
                'yes_ask': 0.96,
                'no_bid': 0.04,
                'no_ask': 0.06,
                'spread': 0.02,
            }
        """
        response = requests.get(
            f"{self.base_url}/markets/{ticker}/orderbook",
            headers=self._get_headers()
        )

        if response.status_code != 200:
            raise Exception(f"Failed to fetch orderbook: {response.text}")

        orderbook = response.json().get('orderbook', {})

        # Calculate bid/ask/spread
        yes_orders = orderbook.get('yes', [])
        no_orders = orderbook.get('no', [])

        orderbook['yes_bid'] = max([o['price'] for o in yes_orders], default=0) if yes_orders else 0
        orderbook['yes_ask'] = min([o['price'] for o in yes_orders], default=1) if yes_orders else 1
        orderbook['no_bid'] = max([o['price'] for o in no_orders], default=0) if no_orders else 0
        orderbook['no_ask'] = min([o['price'] for o in no_orders], default=1) if no_orders else 1
        orderbook['spread'] = orderbook['yes_ask'] - orderbook['yes_bid']

        return orderbook

    def get_market_history(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict]:
        """
        Get historical price/volume data for a market.

        Args:
            ticker: Market ticker
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            limit: Max number of records

        Returns:
            List of historical snapshots:
            [
                {
                    'ts': 1701234567,
                    'yes_price': 0.95,
                    'volume': 1000,
                    'open_interest': 5000,
                    ...
                },
                ...
            ]
        """
        params = {'limit': limit}
        if start_date:
            params['min_ts'] = int(datetime.fromisoformat(start_date).timestamp())
        if end_date:
            params['max_ts'] = int(datetime.fromisoformat(end_date).timestamp())

        response = requests.get(
            f"{self.base_url}/markets/{ticker}/history",
            headers=self._get_headers(),
            params=params
        )

        if response.status_code != 200:
            raise Exception(f"Failed to fetch history: {response.text}")

        return response.json().get('history', [])


# Example usage
if __name__ == '__main__':
    print("Testing Kalshi API\n")
    print("=" * 80)

    # Initialize API (demo mode, read-only without credentials)
    api = KalshiAPI(demo=True)

    # Test 1: Get today's markets
    print("\n1. Fetching KDEN temperature markets...")
    markets = api.get_weather_markets(location='KDEN')

    print(f"\nFound {len(markets)} markets:\n")
    for m in markets[:10]:  # Show first 10
        market_type = m.get('market_type', 'unknown')
        lower = m.get('threshold_lower', 'N/A')
        upper = m.get('threshold_upper', 'N/A')
        price = m.get('yes_price', 'N/A')

        if market_type == 'range':
            desc = f"{lower}-{upper}°F"
        elif market_type == 'upper_tail':
            desc = f"≥{lower}°F"
        elif market_type == 'lower_tail':
            desc = f"<{upper}°F"
        else:
            desc = "unknown"

        print(f"  {m['ticker'][:30]:<30} {desc:<12} Price: ${price}")

    # Test 2: Calculate ensemble probabilities
    print("\n" + "=" * 80)
    print("\n2. Testing probability calculations (μ=87.2°F, σ=1.0°F):\n")

    ensemble_mu = 87.2
    ensemble_sigma = 1.0

    test_cases = [
        ("T < 84°F (lower tail)", None, 84),
        ("84 ≤ T < 85°F (range)", 84, 85),
        ("85 ≤ T < 86°F (range)", 85, 86),
        ("86 ≤ T < 87°F (range)", 86, 87),
        ("87 ≤ T < 88°F (range)", 87, 88),
        ("T ≥ 88°F (upper tail)", 88, None),
    ]

    for desc, lower, upper in test_cases:
        prob = api.calculate_ensemble_probability(
            ensemble_mu, ensemble_sigma, lower, upper
        )
        print(f"  {desc:<25} P = {prob*100:6.2f}%")

    print("\n" + "=" * 80)
    print("\n✓ API tests complete!")
