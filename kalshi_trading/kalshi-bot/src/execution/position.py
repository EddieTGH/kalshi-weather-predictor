import asyncio
import uuid
import logging
import time
from enum import Enum
from typing import Optional, Callable

from src.api.client import KalshiClient
from src.persistence.trade_logger import StateLogger

class PositionState(Enum):
    INIT = "INIT"
    BUYING = "BUYING"
    SELLING = "SELLING"
    CLOSED = "CLOSED"

class Position:
    """
    manages the life cycle of a specific trade on a market.
    """

    def __init__(
            self,
            client: KalshiClient,
            ticker: str,
            side: str,
            count: int,
            buy_price: int,
            sell_price: int,
            expiration_ts: int,
            state_logger: StateLogger,
            logger: Optional[logging.Logger] = None,
            verbosity: int = 1,
            position_id: Optional[str] = None
            ):
        self.id = position_id if position_id else str(uuid.uuid4())
        self.client = client
        self.logger = logger or logging.getLogger(f"Position-{ticker}")
        self.state_logger = state_logger
        self.verbosity = verbosity

        # trading params
        self.ticker = ticker
        self.side = side
        self.target_qty = count
        self.buy_price = buy_price
        self.sell_price = sell_price
        self.expiration_ts = expiration_ts

        # state
        self.state = PositionState.INIT
        self.buy_order_id: Optional[str] = None
        self.filled_qty = 0
        self.sell_order_ids: list[str] = []
        self.sold_qty = 0

        # callbacks
        self.on_new_order: Optional[Callable[[str, str], None]] = None
        self.on_position_closed: Optional[Callable[[str, str, int], None]] = None

        # lock
        self._buy_fill_event = asyncio.Event()
        self._sell_fill_event = asyncio.Event()

    async def start(self):
        """
        main execution loop. Can be called for new or restored positions.
        """
        # Skip buy phase if we're already in SELLING state (restored position)
        if self.state == PositionState.SELLING:
            if self.verbosity >= 2:
                self.logger.info(f"Resuming restored position {self.ticker} in SELLING state")
            # Jump directly to sell phase
            await self._run_sell_phase()
            return

        if self.verbosity >= 2:
            self.logger.info(f"Starting Position {self.ticker}: Buy {self.target_qty} @ {self.buy_price}c")

        self.state_logger.log("NEW_POSITION", {
            "id": self.id,
            "ticker": self.ticker,
            "side": self.side,
            "count": self.target_qty,
            "buy_price": self.buy_price,
            "sell_price": self.sell_price,
            "expiration_ts": self.expiration_ts
        })

        # phase 1: buying
        self.state = PositionState.BUYING

        try:
            buy_client_id = f"{self.id}-buy"
            response = await self.client.place_order(
                ticker=self.ticker,
                action="buy",
                side=self.side,
                count=self.target_qty,
                type="limit",
                price=self.buy_price,
                client_order_id=buy_client_id
            )
            # kalshi returns order dict
            self.buy_order_id = response['order']['order_id']
            if self.verbosity >= 2:
                self.logger.info(f"Buy Order Placed: {self.buy_order_id}")

            self.state_logger.log("ORDER_PLACED", {
                "pos_id": self.id,
                "order_id": self.buy_order_id,
                "action": "buy",
                "qty": self.target_qty,
                "price": self.buy_price
            })

            # Register order with trader
            if self.on_new_order:
                self.on_new_order(self.buy_order_id, self.id)

            # IMMEDIATE POLL: Check if order filled instantly (before WebSocket connected)
            await asyncio.sleep(0.5)  # Brief delay for order to settle
            await self._poll_order_status(self.buy_order_id)

        except Exception as e:
            self.logger.error(f"Failed to place initial buy: {e}")
            self.state = PositionState.CLOSED
            return

        # maximum time we will wait to see orders filled
        TIMEOUT_SECONDS = 300
        start_time = time.time()

        while self.filled_qty < self.target_qty:
            # check if we timed out
            if time.time() - start_time > TIMEOUT_SECONDS:
                self.logger.warning("Buy timeout reached. Cancelling remaining orders...")
                break

            try:
                await asyncio.wait_for(self._buy_fill_event.wait(), timeout=5.0)
                self._buy_fill_event.clear()

            except asyncio.TimeoutError:
                # Periodic polling as backup (every 5 seconds if WebSocket doesn't deliver)
                await self._poll_order_status(self.buy_order_id)
                continue
        
        # cancel remaining buys
        if self.filled_qty < self.target_qty:
            try:
                await self.client.cancel_order(self.buy_order_id)
                if self.verbosity >= 2:
                    self.logger.info("Cancelled remaining buy order.")
            except Exception as e:
                if self.verbosity >= 2:
                    self.logger.warning(f"Could not buy order (might be done): {e}")

        # phase 2: sell
        await self._run_sell_phase()

    async def _run_sell_phase(self):
        """
        Extracted sell phase logic. Can be called for new or restored positions.
        """
        try:
            # First, check if the market is still tradeable by checking its status.
            try:
                market = await self.client.get_market(self.ticker)
                if market is None:
                    self.logger.warning(f"Market {self.ticker} no longer exists. Closing position.")
                    return  # Skips to the 'finally' block

                status = market.get('status')
                # According to KALSHI_API_QUIRKS.md, only 'active' markets are tradeable.
                if status != 'active':
                    self.logger.warning(f"Market {self.ticker} is not 'active' (status: '{status}'). Closing position.")
                    return  # Skips to the 'finally' block
            except Exception as e:
                error_str = str(e).lower()
                is_network_error = any(x in error_str for x in [
                    'nodename nor servname',
                    'connection',
                    'timeout',
                    'errno 8',
                    'errno 11',
                    'temporary failure'
                ])

                if is_network_error:
                    # Network issues - just log and continue, don't give up
                    self.logger.warning(f"Network error checking market status: {e}. Will retry.")

                if time.time() > self.expiration_ts:
                    self.logger.warning(f"Market {self.ticker} has likely expired. Cancelling sell orders and giving up.")
                    return

            self.state = PositionState.SELLING
            if self.verbosity >= 2:
                self.logger.info(f"Entered SELLING state. Total Bought: {self.filled_qty}")

            # Monitor for sell completion
            while self.sold_qty < self.filled_qty:
                if self.verbosity >= 2:
                    self.logger.info(
                        f"Waiting for sells: {self.sold_qty}/{self.filled_qty} sold, "
                        f"{self.filled_qty - self.sold_qty} remaining"
                    )
                try:
                    # Wait for a sell fill event, with a timeout as a fallback
                    await asyncio.wait_for(self._sell_fill_event.wait(), timeout=60.0)
                    self._sell_fill_event.clear()
                    if self.verbosity >= 2:
                        self.logger.info("Sell event received, checking status.")
                except asyncio.TimeoutError:
                    # On timeout, check if market is still active before continuing
                    try:
                        market = await self.client.get_market(self.ticker)
                        if market is None:
                            self.logger.warning(f"Market {self.ticker} no longer exists. Cancelling sell orders and giving up.")
                            # Cancel any outstanding sell orders
                            for sell_order_id in self.sell_order_ids:
                                try:
                                    await self.client.cancel_order(sell_order_id)
                                except Exception:
                                    pass  # Order might already be cancelled/filled
                            break

                        status = market.get('status')
                        if status != 'active':
                            self.logger.warning(f"Market {self.ticker} is no longer active (status: '{status}'). Cancelling sell orders and giving up.")
                            # Cancel any outstanding sell orders
                            for sell_order_id in self.sell_order_ids:
                                try:
                                    await self.client.cancel_order(sell_order_id)
                                except Exception:
                                    pass  # Order might already be cancelled/filled
                            break
                    except Exception as e:
                        # If we can't check status, fall back to timestamp check
                        if time.time() > self.expiration_ts:
                            self.logger.warning(f"Market {self.ticker} has likely expired. Cancelling sell orders and giving up.")
                            # Cancel any outstanding sell orders
                            for sell_order_id in self.sell_order_ids:
                                try:
                                    await self.client.cancel_order(sell_order_id)
                                except Exception:
                                    pass  # Order might already be cancelled/filled
                            break

                    # Verbosity level 2+ for polling messages (avoid spam at level 1)
                    if self.verbosity >= 2:
                        self.logger.info("Sell wait timed out. Polling for status as a fallback.")
                    await self._poll_sell_orders()

        except Exception as e:
            self.logger.error(f"Critical error in sell phase: {e}", exc_info=True)
            if self.verbosity >= 2:
                self.logger.info("Attempting to cancel all sell orders...")
            for sell_order_id in self.sell_order_ids:
                try:
                    await self.client.cancel_order(sell_order_id)
                    if self.verbosity >= 2:
                        self.logger.info(f"Cancelled sell order: {sell_order_id}")
                except Exception as cancel_err:
                    if self.verbosity >= 2:
                        self.logger.warning(f"Could not cancel {sell_order_id}: {cancel_err}")
        finally:
            self.state = PositionState.CLOSED
            if self.verbosity >= 2:
                self.logger.info("Position Closed.")

            # Log closed position event for P&L tracking
            self.state_logger.log("POSITION_CLOSED", {
                "pos_id": self.id,
                "ticker": self.ticker,
                "bought_qty": self.filled_qty,
                "sold_qty": self.sold_qty,
                "buy_price": self.buy_price,
                "sell_price": self.sell_price
            })

            # Notify trader of completion
            if self.on_position_closed:
                cost = self.target_qty * self.buy_price
                self.on_position_closed(self.ticker, self.id, cost)

    async def _poll_sell_orders(self):
        """
        Helper to poll the status of all outstanding sell orders.
        """
        if self.verbosity >= 2:
            self.logger.info(f"Polling {len(self.sell_order_ids)} sell orders.")
        for order_id in self.sell_order_ids:
            await self._poll_order_status(order_id)


    def on_fill(self, order_id: str, quantity: int, price: int):
        """
        callback triggered by WebSocket feed (via Trader)
        """
        # we only care about fills for OUR orders
        if order_id == self.buy_order_id:
            self._handle_buy_fill(quantity)
        elif order_id in self.sell_order_ids:
            self._handle_sell_fill(quantity)

    def _handle_buy_fill(self, quantity: int):
        """
        after we buy, immediately try and sell
        """
        self.filled_qty += quantity
        if self.verbosity >= 0:  # Always show fills (minimal level)
            self.logger.info(f"Filled BUY: +{quantity} (Total: {self.filled_qty}/{self.target_qty})")

        self.state_logger.log("FILLED", {
            "pos_id": self.id,
            "order_id": self.buy_order_id,
            "action": "buy",
            "qty": quantity,
            "total_filled": self.filled_qty
        })

        # trigger the main loop to wake up
        self._buy_fill_event.set()

        # place sell order
        asyncio.create_task(self._place_sell(quantity))

    def _handle_sell_fill(self, quantity: int):
        """
        something was just sold.
        """
        self.sold_qty += quantity
        if self.verbosity >= 0:  # Always show fills (minimal level)
            self.logger.info(f"Filled SELL: +{quantity} (Total Sold: {self.sold_qty})")

        self.state_logger.log("FILLED", {
            "pos_id": self.id,
            "action": "sell",
            "qty": quantity,
            "total_sold": self.sold_qty
        })

        # trigger the main loop to wake up
        self._sell_fill_event.set()

    async def _place_sell(self, qty: int):
        """
        async helper to place a sell order without blocking the fill handler.
        """
        try:
            if self.verbosity >= 1:  # Normal level shows order placements
                self.logger.info(f"Placing Sell for {qty} @ {self.sell_price}c")
            sell_client_id = f"{self.id}-sell-{len(self.sell_order_ids) + 1}"
            resp = await self.client.place_order(
                ticker=self.ticker,
                action="sell",
                side=self.side,
                count=qty,
                type="limit",
                price=self.sell_price,
                client_order_id=sell_client_id
            )
            sell_id = resp['order']['order_id']
            self.sell_order_ids.append(sell_id)

            self.state_logger.log("ORDER_PLACED", {
                "pos_id": self.id,
                "order_id": sell_id,
                "action": "sell",
                "qty": qty,
                "price": self.sell_price
            })

            # Register order with trader
            if self.on_new_order:
                self.on_new_order(sell_id, self.id)
        except Exception as e:
            # 409 Conflict typically means market is closed/expired
            if "409" in str(e):
                if self.verbosity >= 1:
                    self.logger.info(f"Cannot place sell order (market likely closed/expired)")
            else:
                self.logger.error(f"CRITICAL: Failed to place sell order: {e}")

    async def _poll_order_status(self, order_id: str):
        """
        Poll for order status and process any fills that happened before WebSocket connected.
        This is a safety net for instant fills.
        """
        try:
            response = await self.client.get_order(order_id)

            # Handle nested 'order' key
            if "order" in response:
                order_data = response["order"]
            else:
                order_data = response

            # Kalshi API uses 'fill_count' and 'initial_count', not 'count'
            fill_count = order_data.get("fill_count", 0)
            remaining = order_data.get("remaining_count", 0)

            if fill_count > 0 and order_id == self.buy_order_id:
                # Process fills that we missed
                newly_filled = fill_count - self.filled_qty
                if newly_filled > 0:
                    if self.verbosity >= 2:
                        self.logger.info(f"Polling detected {newly_filled} contracts filled (total: {fill_count})")
                    self._handle_buy_fill(newly_filled)
            elif fill_count > 0 and order_id in self.sell_order_ids:
                # Process sell fills that we missed
                # note: this assumes we only have one sell order out for a given position at a time
                # which is not true. this is a bug.
                newly_sold = fill_count - self.sold_qty
                if newly_sold > 0:
                    if self.verbosity >= 2:
                        self.logger.info(f"Polling detected {newly_sold} SELL contracts filled (total: {fill_count})")
                    self._handle_sell_fill(newly_sold)
        except Exception as e:
            # 404 errors are expected for orders that filled instantly and are no longer active
            if "404" in str(e):
                self.logger.debug(f"Order {order_id[:8]}... no longer active (likely filled)")
            else:
                self.logger.warning(f"Failed to poll order status for {order_id}: {e}")