import asyncio
import time
import uuid
import logging
import httpx
from typing import Optional, Any, Union
from urllib.parse import urljoin, urlparse # utility functions

from src.api.auth import KalshiAuth

class KalshiClient:
    """
    Async REST client for kalshi v2 API
    """

    def __init__(self, auth: KalshiAuth, base_url: str = "https://demo-api.kalshi.co/trade-api/v2", logger: Optional[logging.Logger] = None):
        self.auth = auth
        self.base_url = base_url
        self.logger = logger or logging.getLogger(__name__)
        self.client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self):
        """Async context manager entry"""
        self.client = httpx.AsyncClient(timeout=10.0)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.client:
            await self.client.aclose()

    def _ensure_client(self):
        """Ensure client is initialized (for non-context-manager usage)"""
        if self.client is None:
            self.client = httpx.AsyncClient(timeout=10.0)

    async def _request(self, method: str, endpoint: str, params: Optional[dict] = None, data: Optional[dict] = None) -> Any:
        """
        internal wrapper for async HTTP requests with automatic retries and rate limit handling.

        args:
            method: HTTP method (e.g. "GET", "POST", ...)
            endpoint: relative path (e.g. "/portfolio/balance")
            params: query parameters
            data: JSON body parameters
        """
        self._ensure_client()

        # enforce endpoint must start with "/"
        if not endpoint.startswith("/"):
            endpoint = f"/{endpoint}"

        full_url = f"{self.base_url}{endpoint}"

        # parse out the path relative to the domain for signing
        # e.g. /trade-api/v2/...
        parsed_url = urlparse(full_url)
        path_to_sign = parsed_url.path

        # retry configuration
        max_retries = 3
        backoff_factor = 1 # seconds

        for attempt in range(max_retries + 1):
            headers = self.auth.get_rest_headers(method, path_to_sign)
            try:
                response = await self.client.request(
                    method=method,
                    url=full_url,
                    headers=headers,
                    params=params,
                    json=data
                )

                # handle rate limit (code 429)
                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", backoff_factor * (2 ** attempt)))
                    self.logger.warning(f"Rate limited (429). Sleeping for {retry_after}s. Attempt {attempt + 1}/{max_retries}")
                    await asyncio.sleep(retry_after)
                    continue

                # handle 409 Conflict
                if response.status_code == 409:
                    # For POST requests (order placement), a 409 is likely a permanent failure
                    # (market closed, etc.). We should not retry these.
                    if method.upper() == "POST":
                        self.logger.warning(f"Conflict (409) on POST {full_url}. NOT retrying.")
                        response.raise_for_status() # Raise immediately

                    # For other requests (GET, etc.), it might be a transient issue, so we retry.
                    self.logger.warning(f"Conflict (409) on {method} {full_url}. Retrying...")
                    if attempt < max_retries:
                        sleep_time = backoff_factor * (2 ** attempt)
                        await asyncio.sleep(sleep_time)
                        continue
                    else:
                        self.logger.error(f"Persistent 409 error on {method} {full_url} after retries.")
                        response.raise_for_status() # Raise after final attempt

                # handle server errors
                if 500 <= response.status_code <= 600:
                    self.logger.error(f"Server Error {response.status_code}: {response.text}")
                    if attempt <= max_retries:
                        sleep_time = backoff_factor * (2 ** attempt)
                        await asyncio.sleep(sleep_time)
                        continue

                # raise for other client/server errors (400 - 500)
                response.raise_for_status()

                # return None for response code 204 (no content)
                if response.status_code == 204:
                    return None
                return response.json()
            except httpx.HTTPStatusError as e:
                # 404 errors are expected for instant-filled orders (no longer active)
                if e.response.status_code == 404:
                    self.logger.debug(f"Resource not found (404): {method} {full_url}")
                else:
                    self.logger.error(f"Request failed: {method} {full_url} - {e}")
                if attempt == max_retries:
                    raise
            except httpx.HTTPError as e:
                self.logger.error(f"Request failed: {method} {full_url} - {e}")
                if attempt == max_retries:
                    raise

        raise Exception(f"Max retries exceeded for {method} {endpoint}")
    
    # --- market data endpoints ---
    async def get_market(self, ticker: str) -> Optional[dict]:
        """
        Fetch the details of a specified market.
        Returns the market data, or None if market doesn't exist (404).
        """
        response = await self._request("GET", f"/markets/{ticker}")
        if response is None:
            return None
        return response.get("market", {})

    async def get_orderbook(self, ticker: str, depth: int = 100) -> dict:
        """ fetch a snapshot of a market's current orderbook up to specified depth """
        return await self._request("GET", f"/markets/{ticker}/orderbook", params={"depth" : depth})

    async def get_markets(
        self,
        status: Optional[str] = None,
        series_ticker: Optional[str] = None,
        limit: int = 100,
        cursor: Optional[str] = None
    ) -> dict:
        """
        Fetch markets with flexible filtering and pagination support.

        Args:
            status: Market status filter (e.g., "open", "active")
            series_ticker: Filter by series ticker prefix (e.g., "KXNCAAMBGAME")
            limit: Maximum number of results (default: 100)
            cursor: Pagination cursor for fetching next page

        Returns:
            API response with markets list and optional cursor for next page
        """
        params = {"limit": limit}
        if status:
            params["status"] = status
        if series_ticker:
            params["series_ticker"] = series_ticker
        if cursor:
            params["cursor"] = cursor

        return await self._request("GET", "/markets", params=params)

    async def get_open_markets(self, status: str = "open", limit: int = 100) -> dict:
        """ fetch a list of up to {limit} open markets """
        return await self.get_markets(status=status, limit=limit)

    # --- portfolio and trading endpoints
    async def get_balance(self) -> dict:
        """ returns current account balance """
        return await self._request("GET", f"/portfolio/balance")

    async def get_positions(self) -> dict:
        """ returns current open positions """
        return await self._request("GET", "/portfolio/positions")

    async def get_orders(self, status: Optional[str] = None) -> dict:
        """
        fetch orders

        args:
            status: 'reseting', 'executed', or 'canceled'
        """
        params = {}
        if status:
            params['status'] = status
        return await self._request("GET", "/portfolio/orders", params=params)

    async def get_order(self, order_id: str) -> dict:
        """
        fetch details of a specific order by ID
        """
        return await self._request("GET", f"/portfolio/orders/{order_id}")

    async def place_order(
            self,
            ticker: str,
            action: str,
            side: str,
            count: int,
            type: str = "limit",
            price: Optional[int] = None,
            client_order_id: Optional[str] = None
        ) -> dict:
        """
        place a new order.

        args:
            ticker: Market ticker (e.g. 'KXNFL-23OCT-GB-DEN-W')
            action: 'buy' or 'sell'
            side: 'yes' or 'no'
            count: Number of contracts
            type: 'limit' or 'market'
            price: Price in CENTS (1-99). Required for limit orders.
            client_order_id: Unique UUID. Generated automatically if None.
        """
        if type == 'limit' and price is None:
            raise ValueError("Price is required for limit orders.")

        # idempotency key
        if not client_order_id:
            client_order_id = str(uuid.uuid4())

        payload = {
            "ticker": ticker,
            "action": action,
            "side": side,
            "count": count,
            "type": type,
            "client_order_id": client_order_id
        }

        # explicit about which type of order we have
        if type == "limit":
            if side.lower() == "yes":
                payload["yes_price"] = price
            else:
                payload["no_price"] = price

        self.logger.info(f"Placing Order: {action} {count} {side} @ {price} on {ticker} (ID: {client_order_id})")

        return await self._request("POST", "/portfolio/orders", data=payload)

    async def cancel_order(self, order_id: str) -> dict:
        """ cancel order by order id """
        self.logger.info(f"Cancelling order: {order_id}")
        return await self._request("DELETE", f"/portfolio/orders/{order_id}")