"""
Kalshi API Client.

This module provides the KalshiClient class for making authenticated
requests to the Kalshi API.
"""

import datetime
import requests
from typing import Any, Optional

from .config import API_KEY_ID, PRIVATE_KEY_PATH, BASE_URL, PUBLIC_BASE_URL, API_VERSION
from .auth import load_private_key, create_signature


class KalshiClient:
    """
    Client for interacting with the Kalshi API.

    Supports both authenticated requests (for trading) and public requests
    (for market data).
    """

    def __init__(
        self,
        api_key_id: str = API_KEY_ID,
        private_key_path: str = PRIVATE_KEY_PATH,
        base_url: str = BASE_URL,
        use_public_api: bool = True
    ):
        """
        Initialize the Kalshi client.

        Args:
            api_key_id: Your Kalshi API key ID
            private_key_path: Path to your private key PEM file
            base_url: Base URL for authenticated requests
            use_public_api: If True, use public API for market data (no auth needed)
        """
        self.api_key_id = api_key_id
        self.private_key_path = private_key_path
        self.base_url = base_url
        self.public_base_url = PUBLIC_BASE_URL
        self.use_public_api = use_public_api
        self._private_key = None

    @property
    def private_key(self):
        """Lazy-load the private key only when needed."""
        if self._private_key is None:
            self._private_key = load_private_key(self.private_key_path)
        return self._private_key

    def _get_auth_headers(self, method: str, path: str) -> dict:
        """Generate authentication headers for a request."""
        timestamp = str(int(datetime.datetime.now(datetime.timezone.utc).timestamp() * 1000))
        signature = create_signature(self.private_key, timestamp, method, path)

        return {
            'KALSHI-ACCESS-KEY': self.api_key_id,
            'KALSHI-ACCESS-SIGNATURE': signature,
            'KALSHI-ACCESS-TIMESTAMP': timestamp
        }

    def get(self, path: str, params: Optional[dict] = None, authenticated: bool = False) -> dict:
        """
        Make a GET request to the Kalshi API.

        Args:
            path: API endpoint path (e.g., '/markets')
            params: Optional query parameters
            authenticated: If True, include auth headers (required for trading endpoints)

        Returns:
            JSON response as dictionary
        """
        full_path = f"{API_VERSION}{path}"

        # Build URL with query params for signing
        if params:
            query_string = '&'.join(f"{k}={v}" for k, v in params.items() if v is not None)
            if query_string:
                full_path = f"{full_path}?{query_string}"

        # Choose base URL
        if authenticated:
            url = self.base_url + full_path
            headers = self._get_auth_headers("GET", full_path)
        else:
            url = self.public_base_url + full_path
            headers = {}

        response = requests.get(url, headers=headers)
        response.raise_for_status()
        return response.json()

    def post(self, path: str, data: Optional[dict] = None) -> dict:
        """
        Make an authenticated POST request to the Kalshi API.

        Args:
            path: API endpoint path
            data: Request body as dictionary

        Returns:
            JSON response as dictionary
        """
        full_path = f"{API_VERSION}{path}"
        url = self.base_url + full_path
        headers = self._get_auth_headers("POST", full_path)
        headers['Content-Type'] = 'application/json'

        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()

    def delete(self, path: str) -> dict:
        """
        Make an authenticated DELETE request to the Kalshi API.

        Args:
            path: API endpoint path

        Returns:
            JSON response as dictionary (or empty dict if 204 No Content)
        """
        full_path = f"{API_VERSION}{path}"
        url = self.base_url + full_path
        headers = self._get_auth_headers("DELETE", full_path)

        response = requests.delete(url, headers=headers)
        response.raise_for_status()

        # DELETE may return 204 No Content
        if response.status_code == 204:
            return {}
        return response.json()
