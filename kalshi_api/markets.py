"""
Market data retrieval functions.

This module provides high-level functions for fetching and filtering
market data from the Kalshi API.
"""

from typing import List, Optional

from .client import KalshiClient
from .models import Market, Series


def get_series(client: KalshiClient, series_ticker: str) -> Series:
    """
    Fetch information about a series.

    Args:
        client: KalshiClient instance
        series_ticker: The series ticker (e.g., "KXHIGHNY")

    Returns:
        Series object with metadata
    """
    response = client.get(f"/series/{series_ticker}")
    return Series.from_api_response(response['series'])


def get_markets_by_series(
    client: KalshiClient,
    series_tickers: list[str],
    status: Optional[str] = None,
    limit: int = 100
) -> List[Market]:
    """
    Fetch all markets belonging to a series.

    This is the main function for getting sub-markets of a series.
    It handles pagination automatically to retrieve all markets.

    Args:
        client: KalshiClient instance
        series_tickers: List of series tickers to filter by (e.g., ["KXHIGHNY", "KXHIGHNZ"])
        status: Optional filter - "unopened", "open", "closed", "settled"
                Pass None to get all statuses
        limit: Number of results per page (max 1000)

    Returns:
        List of Market objects

    Example:
        >>> client = KalshiClient()
        >>> markets = get_markets_by_series(client, ["KXHIGHNY", "KXHIGHNZ"], status="open")
        >>> for m in markets:
        ...     print(f"{m.ticker}: {m.title}")
    """
    all_markets = []
    cursor = None
    for series_ticker in series_tickers:
        print("series_ticker:", series_ticker)
        while True:
            params = {
                'series_ticker': series_ticker,
                'limit': limit,
            }

            if status:
                params['status'] = status

            if cursor:
                params['cursor'] = cursor

            response = client.get("/markets", params=params)

            # Convert raw data to Market objects
            for market_data in response.get('markets', []):
                market = Market.from_api_response(market_data)
                all_markets.append(market)

            # Check for more pages
            cursor = response.get('cursor')
            if not cursor:
                break

    return all_markets


def get_market(client: KalshiClient, ticker: str) -> Market:
    """
    Fetch a single market by its ticker.

    Args:
        client: KalshiClient instance
        ticker: Market ticker (e.g., "KXHIGHNY-24NOV21-T50")

    Returns:
        Market object
    """
    response = client.get(f"/markets/{ticker}")
    return Market.from_api_response(response['market'])


def get_open_markets_by_serieses(client: KalshiClient, series_tickers: list[str]) -> List[Market]:
    """
    Convenience function to get only open (tradeable) markets in a series.

    Args:
        client: KalshiClient instance
        series_tickers: The list of series tickers to filter by

    Returns:
        List of Market objects with status "open"
    """
    return get_markets_by_series(client, series_tickers, status="open")
