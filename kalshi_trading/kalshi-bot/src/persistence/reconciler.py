import logging
from typing import Dict, List, Set
from collections import defaultdict

from src.api.client import KalshiClient
from src.persistence.trade_logger import StateLogger

class StateReconciler:
    def __init__(self, client: KalshiClient, state_logger: StateLogger, logger: logging.Logger = None, verbosity: int = 1):
        self.client = client
        self.state_logger = state_logger
        self.logger = logger or logging.getLogger(__name__)
        self.verbosity = verbosity

    async def reconcile(self) -> tuple[Dict[str, Dict], Set[str]]:
        """
        Reads trade_history.jsonl and reconciles with live API state.

        Returns:
            (active_positions, held_tickers)
            - active_positions: Dict of position data ready for restoration
            - held_tickers: Set of tickers we currently hold (for RiskManager bootstrap)
        """
        events = self.state_logger.read_all()

        if not events:
            if self.verbosity >= 2:
                self.logger.info("No prior state found. Starting fresh.")
            return {}, set()

        if self.verbosity >= 2:
            self.logger.info(f"Replaying {len(events)} events from history...")

        positions = {}
        order_to_pos = {}

        for event in events:
            event_type = event.get("type")

            if event_type == "NEW_POSITION":
                pos_id = event["id"]
                positions[pos_id] = {
                    "id": pos_id,
                    "ticker": event["ticker"],
                    "side": event["side"],
                    "count": event["count"],
                    "buy_price": event["buy_price"],
                    "sell_price": event["sell_price"],
                    "expiration_ts": event["expiration_ts"],
                    "buy_order_id": None,
                    "filled_qty": 0,
                    "sell_order_ids": [],
                    "sold_qty": 0
                }

            elif event_type == "ORDER_PLACED":
                pos_id = event["pos_id"]
                order_id = event["order_id"]
                action = event["action"]

                order_to_pos[order_id] = pos_id

                # Skip if position was already closed
                if pos_id not in positions:
                    continue

                if action == "buy":
                    positions[pos_id]["buy_order_id"] = order_id
                elif action == "sell":
                    positions[pos_id]["sell_order_ids"].append(order_id)

            elif event_type == "FILLED":
                pos_id = event["pos_id"]
                action = event["action"]
                qty = event["qty"]

                # Skip if position was already closed
                if pos_id not in positions:
                    continue

                if action == "buy":
                    positions[pos_id]["filled_qty"] += qty
                elif action == "sell":
                    positions[pos_id]["sold_qty"] += qty

            elif event_type == "POSITION_CLOSED":
                # Mark position as fully closed by removing it from consideration
                pos_id = event["pos_id"]
                if pos_id in positions:
                    del positions[pos_id]

        active_positions = {k: v for k, v in positions.items() if v["filled_qty"] > v["sold_qty"]}

        if not active_positions:
            if self.verbosity >= 2:
                self.logger.info("No active positions to restore.")
            # Still check API for orphaned holdings
            held_tickers = await self._get_held_tickers_from_api()
            return {}, held_tickers

        if self.verbosity >= 2:
            self.logger.info(f"Found {len(active_positions)} positions to check with API...")

        # Sync with API and get current holdings
        for pos_id, pos_data in active_positions.items():
            await self._sync_with_api(pos_data)

        # Get live orders for matching
        active_positions = await self._enrich_with_live_orders(active_positions, order_to_pos)

        # Get all tickers we're currently holding
        held_tickers = await self._get_held_tickers_from_api()

        return active_positions, held_tickers

    async def _get_held_tickers_from_api(self) -> Set[str]:
        """
        Query Kalshi API for currently held positions.

        Returns:
            Set of ticker symbols we currently hold
        """
        try:
            response = await self.client.get_positions()
            positions = response.get("market_positions", [])

            held = set()
            for pos in positions:
                ticker = pos.get("ticker")
                position_value = pos.get("position", 0)
                if ticker and position_value > 0:
                    held.add(ticker)

            if held:
                if self.verbosity >= 2:
                    self.logger.info(f"API reports holdings in {len(held)} tickers: {', '.join(held)}")
                elif self.verbosity >= 1:
                    self.logger.info(f"API reports holdings in {len(held)} tickers")

            return held

        except Exception as e:
            self.logger.error(f"Failed to fetch positions from API: {e}")
            return set()

    async def _enrich_with_live_orders(self, positions: Dict, order_to_pos: Dict) -> Dict[str, Dict]:
        """
        Enrich position data with live order information from API.
        This helps us restore positions with their current sell orders.

        Args:
            positions: Position data from history
            order_to_pos: Mapping of order IDs to position IDs

        Returns:
            Enriched position data with live_orders field
        """
        try:
            # Get active (resting) orders from API
            response = await self.client.get_orders(status="resting")
            live_orders = response.get("orders", [])

            if not live_orders:
                if self.verbosity >= 2:
                    self.logger.info("No active orders found in API.")
                # Add empty live_orders to all positions
                for pos_data in positions.values():
                    pos_data["live_orders"] = []
                return positions

            # Match live orders to positions
            for order in live_orders:
                order_id = order.get("order_id")
                pos_id = order_to_pos.get(order_id)

                if pos_id and pos_id in positions:
                    if "live_orders" not in positions[pos_id]:
                        positions[pos_id]["live_orders"] = []
                    positions[pos_id]["live_orders"].append(order)

                    if self.verbosity >= 2:
                        action = order.get("action")
                        ticker = order.get("ticker")
                        self.logger.info(f"Found live {action} order for {ticker} (pos: {pos_id[:8]}...)")

            # Ensure all positions have live_orders field
            for pos_data in positions.values():
                if "live_orders" not in pos_data:
                    pos_data["live_orders"] = []

            return positions

        except Exception as e:
            self.logger.error(f"Failed to fetch live orders: {e}")
            # Add empty live_orders on error
            for pos_data in positions.values():
                pos_data["live_orders"] = []
            return positions

    async def _sync_with_api(self, pos_data: Dict):
        """
        Checks if any orders were filled while bot was offline.
        """
        buy_order_id = pos_data.get("buy_order_id")
        if buy_order_id:
            await self._check_order_status(buy_order_id, pos_data, "buy")

        for sell_order_id in pos_data.get("sell_order_ids", []):
            await self._check_order_status(sell_order_id, pos_data, "sell")

    async def _check_order_status(self, order_id: str, pos_data: Dict, action: str):
        """
        Queries API for order status and updates pos_data if needed.
        """
        try:
            orders = await self.client.get_orders()
            for order in orders.get("orders", []):
                if order["order_id"] == order_id:
                    status = order.get("status")
                    remaining = order.get("remaining_count", 0)
                    filled = order.get("count", 0) - remaining

                    if action == "buy" and filled > pos_data["filled_qty"]:
                        delta = filled - pos_data["filled_qty"]
                        pos_data["filled_qty"] = filled
                        if self.verbosity >= 2:
                            self.logger.info(f"Detected offline fill: +{delta} on buy order {order_id}")
                        self.state_logger.log("FILLED", {
                            "pos_id": pos_data["id"],
                            "order_id": order_id,
                            "action": "buy",
                            "qty": delta,
                            "total_filled": filled
                        })

                    elif action == "sell":
                        previous_sold = pos_data["sold_qty"]
                        if filled > previous_sold:
                            delta = filled - previous_sold
                            pos_data["sold_qty"] = filled
                            if self.verbosity >= 2:
                                self.logger.info(f"Detected offline fill: +{delta} on sell order {order_id}")
                            self.state_logger.log("FILLED", {
                                "pos_id": pos_data["id"],
                                "order_id": order_id,
                                "action": "sell",
                                "qty": delta,
                                "total_sold": filled
                            })
                    break

        except Exception as e:
            self.logger.warning(f"Failed to check order {order_id}: {e}")
