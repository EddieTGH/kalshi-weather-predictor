import asyncio
import logging
import time
from typing import Dict, Optional, Callable

from src.api.client import KalshiClient
from src.api.feed import KalshiFeed
from src.execution.position import Position, PositionState
from src.execution.risk_manager import RiskManager
from src.analytics.pnl_tracker import PnLTracker
from src.persistence.trade_logger import StateLogger

class Trader:
    """
    The Orchestrator.
    1. Spawns new Positions.
    2. Maintains a registry of active trades.
    3. Routes WebSocket messages (fills) to the correct Position.
    4. Enforces risk limits via RiskManager.
    """

    def __init__(
        self,
        client: KalshiClient,
        feed: KalshiFeed,
        state_logger: StateLogger,
        risk_manager: RiskManager,
        pnl_tracker: PnLTracker,
        logger: Optional[logging.Logger] = None,
        verbosity: int = 1
    ):
        self.client = client
        self.feed = feed
        self.state_logger = state_logger
        self.risk_manager = risk_manager
        self.pnl_tracker = pnl_tracker
        self.logger = logger or logging.getLogger(__name__)
        self.verbosity = verbosity

        # Registry
        self.positions: Dict[str, Position] = {} # Position ID -> Position Object
        self.order_map: Dict[str, str] = {}      # Order ID -> Position ID

        self.running = False

    async def start(self):
        """
        Main Event Loop.
        Consumes messages from the Feed Queue and routes them.
        """
        self.running = True
        if self.verbosity >= 2:
            self.logger.info("Trader Engine Started. Listening for fills...")
        
        while self.running:
            # 1. Pop message from queue with timeout to detect feed stalls
            try:
                msg = await asyncio.wait_for(self.feed.queue.get(), timeout=30.0)
            except asyncio.TimeoutError:
                # No messages for 30 seconds - feed might be stalled but queue is just empty
                if self.verbosity >= 2:
                    self.logger.debug("No messages received for 30s")
                continue

            try:
                msg_type = msg.get("type")

                # 2. Route Fills
                if msg_type == "fill":
                    await self._handle_fill(msg)

                # We can add 'orderbook_delta' logic here later

            except Exception as e:
                self.logger.error(f"Error processing message: {e}", exc_info=True)
            finally:
                self.feed.queue.task_done()

    async def spawn_position(self, ticker: str, side: str, count: int, buy_price: int, sell_price: int):
        """
        Factory method to create and start a new trade.
        """
        # Risk check via RiskManager
        cost_cents = count * buy_price
        can_open, reason = self.risk_manager.can_open_position(ticker, cost_cents)

        if not can_open:
            if self.verbosity >= 1:
                self.logger.warning(
                    f"Trade BLOCKED on {ticker}: {reason}"
                )
            return  # Don't raise, just skip this trade

        # Default expiration: 4 hours from now (simple logic for now)
        expiration = int(time.time()) + (4 * 3600)

        # 1. Create Position
        pos = Position(
            client=self.client,
            ticker=ticker,
            side=side,
            count=count,
            buy_price=buy_price,
            sell_price=sell_price,
            expiration_ts=expiration,
            state_logger=self.state_logger,
            logger=self.logger, # Share the main logger for cleanliness
            verbosity=self.verbosity
        )

        # 2. Wire up the callbacks
        pos.on_new_order = self._register_order_link
        pos.on_position_closed = self._on_position_closed

        # 3. Add to Registry
        self.positions[pos.id] = pos
        self.risk_manager.on_position_opened(ticker, cost_cents)

        if self.verbosity >= 2:
            self.logger.info(
                f"Spawned Position {pos.id} on {ticker} "
                f"(Cost: {cost_cents}¢, Exposure: ${self.risk_manager.total_exposure_cents/100:.2f})"
            )

        # 4. Subscribe to ticker for fill events
        await self.feed.subscribe([ticker])

        # 5. Start the Position Task (Non-blocking)
        asyncio.create_task(pos.start())

    async def restore_position(self, pos_data: Dict, held_tickers: set):
        """
        Restore a position from previous session.

        This is called on startup to resume positions that were active
        when the bot was stopped.

        Args:
            pos_data: Position data from reconciler with keys:
                - id, ticker, side, count, buy_price, sell_price
                - expiration_ts, filled_qty, sold_qty
                - sell_order_ids, live_orders
            held_tickers: Set of tickers we currently hold according to API
        """
        pos_id = pos_data["id"]
        ticker = pos_data["ticker"]
        filled_qty = pos_data["filled_qty"]
        sold_qty = pos_data["sold_qty"]

        # Check if position is actually still open
        if filled_qty <= sold_qty:
            if self.verbosity >= 2:
                self.logger.info(f"Position {pos_id[:8]}... on {ticker} already closed. Skipping restoration.")
            return

        # Check if we no longer hold this ticker (market settled or contracts sold outside bot)
        if ticker not in held_tickers:
            if self.verbosity >= 1:
                self.logger.info(f"Position {pos_id[:8]}... on {ticker} no longer held (settled or sold). Marking as closed.")

            # Log the closure to state history (prevents re-restoration on restart)
            self.state_logger.log("POSITION_CLOSED", {
                "pos_id": pos_id,
                "ticker": ticker,
                "bought_qty": filled_qty,
                "sold_qty": sold_qty,
                "buy_price": pos_data["buy_price"],
                "sell_price": pos_data["sell_price"]
            })

            # Log the closure for P&L tracking
            position_data = {
                'ticker': ticker,
                'bought_qty': filled_qty,
                'sold_qty': sold_qty,
                'buy_price': pos_data["buy_price"],
                'sell_price': pos_data["sell_price"]
            }
            self.pnl_tracker.on_position_closed(position_data)
            return

        if self.verbosity >= 2:
            self.logger.info(
                f"Restoring Position {pos_id[:8]}... on {ticker}: "
                f"bought={filled_qty}, sold={sold_qty}, remaining={filled_qty - sold_qty}"
            )

        # Create Position object with original ID
        pos = Position(
            client=self.client,
            ticker=ticker,
            side=pos_data["side"],
            count=pos_data["count"],
            buy_price=pos_data["buy_price"],
            sell_price=pos_data["sell_price"],
            expiration_ts=pos_data["expiration_ts"],
            state_logger=self.state_logger,
            logger=self.logger,
            verbosity=self.verbosity,
            position_id=pos_id
        )

        # Restore state
        pos.state = PositionState.SELLING  # Already bought
        pos.filled_qty = filled_qty
        pos.sold_qty = sold_qty
        pos.buy_order_id = pos_data.get("buy_order_id")

        # Restore sell orders
        live_orders = pos_data.get("live_orders", [])
        for order in live_orders:
            if order.get("action") == "sell":
                order_id = order.get("order_id")
                pos.sell_order_ids.append(order_id)
                self._register_order_link(order_id, pos_id)
                if self.verbosity >= 2:
                    self.logger.info(f"  Restored sell order: {order_id}")

        # Wire up callbacks
        pos.on_new_order = self._register_order_link
        pos.on_position_closed = self._on_position_closed

        # Add to registry
        self.positions[pos_id] = pos

        # Update RiskManager
        cost_cents = pos_data["count"] * pos_data["buy_price"]
        self.risk_manager.on_position_opened(ticker, cost_cents)

        # Subscribe to ticker
        await self.feed.subscribe([ticker])

        # If no sell orders exist, place them
        if not pos.sell_order_ids:
            remaining = filled_qty - sold_qty
            if remaining > 0:
                if self.verbosity >= 2:
                    self.logger.info(f"  No active sell orders. Placing sell for {remaining} contracts...")
                asyncio.create_task(pos._place_sell(remaining))

        # Start position task in SELLING mode (reuses Position.start() logic)
        asyncio.create_task(pos.start())

    def _register_order_link(self, order_id: str, position_id: str):
        """
        Callback used by Positions to register their orders with the Trader.
        Enables the routing map.
        """
        self.order_map[order_id] = position_id
        self.logger.debug(f"Mapped Order {order_id} -> Position {position_id}")

    def _on_position_closed(self, ticker: str, position_id: str, cost_cents: int):
        """
        Callback when a position completes.
        Notifies RiskManager to release exposure and update cooldown.
        Notifies PnLTracker to calculate and log P&L.
        Cleans up order_map and position registry to prevent memory leaks.
        """
        # Get position for P&L calculation
        pos = self.positions.get(position_id)
        if pos:
            # Calculate P&L
            position_data = {
                'ticker': ticker,
                'bought_qty': pos.filled_qty,
                'sold_qty': pos.sold_qty,
                'buy_price': pos.buy_price,
                'sell_price': pos.sell_price
            }
            self.pnl_tracker.on_position_closed(position_data)

            # Clean up order_map entries to prevent memory leak
            if pos.buy_order_id:
                self.order_map.pop(pos.buy_order_id, None)
            for sell_order_id in pos.sell_order_ids:
                self.order_map.pop(sell_order_id, None)

            # Remove position from registry
            self.positions.pop(position_id, None)

        # Release risk
        self.risk_manager.on_position_closed(ticker, cost_cents)
        if self.verbosity >= 2:
            self.logger.info(
                f"Position {position_id[:8]}... completed for {ticker}. "
                f"Released ${cost_cents/100:.2f}. "
                f"Exposure: ${self.risk_manager.total_exposure_cents/100:.2f}"
            )

    async def _handle_fill(self, msg: Dict):
        """
        Routes a fill message to the correct Position.
        """
        order_id = msg.get("order_id")
        if not order_id:
            return
            
        # Lookup the Position ID
        pos_id = self.order_map.get(order_id)
        if not pos_id:
            # This happens if a fill comes in for an order we didn't place
            # (e.g. manual trade on the website, or old session)
            if self.verbosity >= 1:
                self.logger.warning(
                    f"Received fill for unknown order_id: {order_id}. "
                    f"This may be an orphaned order or from a previous session."
                )
            return
            
        # Get the Position Object
        position = self.positions.get(pos_id)
        if position:
            qty = msg.get("count", 0)
            price = msg.get("price", 0)
            # Notify the position
            position.on_fill(order_id, qty, price)