import asyncio
import json
import logging
from typing import Optional

import websockets
from src.api.auth import KalshiAuth

class KalshiFeed:
    """
    manages websocket connections to kalshi.
    handles: authentication, auto-reconnection, and subscription management.
    """

    def __init__(self, auth: KalshiAuth, queue: asyncio.Queue, ws_url: str = "wss://demo-api.kalshi.co/trade-api/ws/v2", logger: Optional[logging.Logger] = None):
        self.auth = auth
        self.queue = queue
        self.logger = logger or logging.getLogger(__name__)
        self.url = ws_url

        self.connection: Optional[websockets.WebSocketClientProtocol] = None
        self.running = False
        self.active_tickers: set[str] = set()
        self.msg_id_counter = 1

    async def connect(self):
        """
        main loop. maintains connection forever until stop() is called
        """
        self.running = True
        backoff = 1 # how long to wait before attempting reconnect

        while self.running:
            try:
                headers = self.auth.get_websocket_auth()
                self.logger.debug(f"Connecting to WebSocket: {self.url}")

                async with websockets.connect(
                    self.url,
                    additional_headers=headers,
                    ping_interval=20,  # Send ping every 20 seconds
                    ping_timeout=10    # Wait 10 seconds for pong, reconnect if no response
                ) as websocket:
                    self.connection = websocket
                    self.logger.debug("WebSocket connected!")
                    backoff = 1 # reset wait time

                    if self.active_tickers:
                        await self._send_subscribe(list(self.active_tickers))

                    async for message in websocket:
                        data = json.loads(message)

                        # filter out 'subscription' messages because there are too many
                        if data.get("type") == "subscribe":
                            self.logger.debug(f"Subscription confirmed: {data}")
                            continue

                        # put valid market data into the queue
                        await self.queue.put(data)

            except (websockets.ConnectionClosed, asyncio.TimeoutError, OSError) as e:
                self.logger.warning(f"WebSocket connection lost: {e}")
            except Exception as e:
                self.logger.error(f"WebSocket Critical Error: {e}", exc_info=True)

            # attempt reconnect
            if self.running:
                sleep_time = min(backoff, 60) # don't wait longer the a minute
                self.logger.info(f"Reconnecting in {sleep_time}s...")
                await asyncio.sleep(sleep_time)
                backoff *= 2

    async def subscribe(self, tickers: list[str]):
        """
        subscribe to a new ticker. will be remembered on reconnect
        """
        new_tickers = [t for t in tickers if t not in self.active_tickers]
        if not new_tickers:
            return

        self.active_tickers.update(new_tickers)

        if self.connection:
            await self._send_subscribe(new_tickers)

    async def _send_subscribe(self, tickers: list[str]):
        """
        construct and send the JSON payload
        """
        self.msg_id_counter += 1
        msg = {
            "id": self.msg_id_counter,
            "cmd": "subscribe",
            "params": {
                "channels": ["orderbook_delta", "ticker", "fill"],
                "market_tickers": tickers
            }
        }
        try:
            await self.connection.send(json.dumps(msg))
            self.logger.debug(f"Subscribed to {len(tickers)} markets.")
        except Exception as e:
            self.logger.error(f"Failed to send subscription: {e}") 
