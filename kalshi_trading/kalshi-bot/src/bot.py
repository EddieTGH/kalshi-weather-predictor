import asyncio
import logging
import os
import signal
import sys
from typing import List, Dict
from dataclasses import dataclass

from dotenv import load_dotenv

from src.api.auth import KalshiAuth
from src.api.client import KalshiClient
from src.api.feed import KalshiFeed
from src.execution.orchestrator import Trader
from src.execution.risk_manager import RiskManager
from src.analytics.pnl_tracker import PnLTracker
from src.persistence.trade_logger import StateLogger
from src.persistence.reconciler import StateReconciler
from src.strategies.base import Component

@dataclass
class BotContext:
    """
    Context provided to components.
    """
    client: KalshiClient
    feed: KalshiFeed
    trader: Trader
    verbosity: int = 1

    async def subscribe(self, tickers: list[str]):
        """Subscribe to market data."""
        await self.feed.subscribe(tickers)

    async def signal(self, ticker: str, *, side: str, buy: int, sell: int, count: int):
        """Emit a trade signal."""
        await self.trader.spawn_position(
            ticker=ticker,
            side=side,
            count=count,
            buy_price=buy,
            sell_price=sell
        )


class Bot:
    """
    Main orchestrator. Handles infrastructure setup and runs components.
    """

    def __init__(self, max_exposure_cents: int = 500, max_position_count: int = None, verbosity: int = 1):
        """
        Args:
            max_exposure_cents: Maximum total capital at risk in cents (e.g., 500 = $5.00)
            max_position_count: Maximum number of concurrent positions (None = unlimited)
            verbosity: Log verbosity level (0=minimal, 1=normal, 2=verbose)
        """
        self.max_exposure_cents = max_exposure_cents
        self.max_position_count = max_position_count
        self.verbosity = verbosity
        self.components: List[Component] = []
        self.logger = logging.getLogger("Bot")

        # Infrastructure (created in _setup)
        self.ctx: BotContext = None
        self.loop: asyncio.AbstractEventLoop = None

    def add(self, component: Component) -> 'Bot':
        """
        Add a component (strategy, observer, etc.) to the bot.
        Returns self for chaining.
        """
        self.components.append(component)
        return self

    def run(self):
        """
        Setup infrastructure and run all components.
        """
        # Setup
        load_dotenv()
        self._configure_logging()

        # Event loop
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        # Signal handlers
        signals = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)
        for s in signals:
            self.loop.add_signal_handler(
                s, lambda s=s: asyncio.create_task(self._shutdown(signal=s))
            )

        # Run
        try:
            self.loop.run_until_complete(self._main())
        finally:
            self.loop.close()
            self.logger.info("Shutdown complete.")

    def _configure_logging(self):
        """
        Setup logging to file and console.
        """
        # Use absolute path based on this file's location
        bot_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        log_path = os.path.join(bot_dir, 'logs', 'bot.log')
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
            datefmt='%H:%M:%S',
            handlers=[
                logging.FileHandler(log_path),
                logging.StreamHandler()
            ]
        )

        # Suppress noisy HTTP client logs
        logging.getLogger("httpx").setLevel(logging.WARNING)

    async def _setup_infrastructure(self):
        """
        Initialize all infrastructure (auth, client, feed, trader, state).
        """
        # Load credentials
        key_id = os.getenv("KALSHI_API_KEY")
        key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH")

        if not key_id or not key_path:
            self.logger.error("Missing KALSHI_API_KEY or KALSHI_PRIVATE_KEY_PATH in .env")
            sys.exit(1)

        # API URLs
        api_url = "https://api.elections.kalshi.com/trade-api/v2"
        ws_url = "wss://api.elections.kalshi.com/trade-api/ws/v2"

        # Create adapters
        try:
            auth = KalshiAuth(key_id=key_id, private_key_path=key_path)
            client = KalshiClient(auth=auth, base_url=api_url)

            feed_queue = asyncio.Queue()
            feed = KalshiFeed(auth=auth, queue=feed_queue, ws_url=ws_url)

        except Exception as e:
            self.logger.critical(f"Adapter init failed: {e}")
            sys.exit(1)

        # State management
        state_logger = StateLogger("data/trade_history.jsonl")
        reconciler = StateReconciler(
            client=client,
            state_logger=state_logger,
            logger=self.logger,
            verbosity=self.verbosity
        )

        if self.verbosity >= 1:
            self.logger.info("Reconciling prior state...")
        active_positions, held_tickers = await reconciler.reconcile()

        # Create RiskManager
        risk_manager = RiskManager(
            max_exposure_cents=self.max_exposure_cents,
            max_position_count=self.max_position_count,
            logger=self.logger,
            verbosity=self.verbosity
        )

        # Bootstrap RiskManager from reconciled state and/or API
        await risk_manager.bootstrap(
            client=client,
            held_tickers=held_tickers if held_tickers else None,
            active_positions=active_positions if active_positions else None
        )

        # Create P&L tracker
        pnl_tracker = PnLTracker(logger=self.logger, verbosity=self.verbosity)

        # Create trader
        trader = Trader(
            client=client,
            feed=feed,
            state_logger=state_logger,
            risk_manager=risk_manager,
            pnl_tracker=pnl_tracker,
            logger=self.logger,
            verbosity=self.verbosity
        )

        # Store for restoration
        self._trader = trader
        self._active_positions = active_positions
        self._held_tickers = held_tickers

        # Create context
        self.ctx = BotContext(client=client, feed=feed, trader=trader, verbosity=self.verbosity)

        # Inject context into all components
        for component in self.components:
            component.ctx = self.ctx

    async def _watchdog(self):
        """
        Periodic health check to detect freezes and monitor bot status.
        Logs every 5 minutes with active position count and queue size.
        """
        while True:
            await asyncio.sleep(300)  # Every 5 minutes
            if self.verbosity >= 1:
                active_positions = len(self.ctx.trader.positions)
                queue_size = self.ctx.feed.queue.qsize()
                self.logger.info(
                    f"[WATCHDOG] Active positions: {active_positions}, "
                    f"Queue size: {queue_size}"
                )

    async def _main(self):
        """
        Main event loop. Starts all components and core tasks.
        """
        # Setup infrastructure (must be done in async context for API calls)
        await self._setup_infrastructure()

        # Core tasks
        tasks = [
            asyncio.create_task(self.ctx.feed.connect(), name="Feed"),
            asyncio.create_task(self.ctx.trader.start(), name="Trader"),
            asyncio.create_task(self._watchdog(), name="Watchdog"),
        ]

        # Restore active positions before starting components
        if self._active_positions:
            if self.verbosity >= 1:
                self.logger.info(f"Restoring {len(self._active_positions)} active positions...")
            for pos_id, pos_data in self._active_positions.items():
                try:
                    await self._trader.restore_position(pos_data, self._held_tickers)
                except Exception as e:
                    self.logger.error(f"Failed to restore position {pos_id[:8]}...: {e}", exc_info=True)
            if self.verbosity >= 1:
                self.logger.info("Position restoration complete.")

        # Component tasks
        for i, component in enumerate(self.components):
            task = asyncio.create_task(component.run(), name=f"Component-{i}")
            tasks.append(task)

        # Run
        try:
            if self.verbosity >= 1:
                self.logger.info(f"Bot online. Running {len(self.components)} component(s). Press Ctrl+C to stop.")
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            self.logger.info("Main loop cancelled.")
        except Exception as e:
            self.logger.critical(f"Crash: {e}", exc_info=True)

    async def _shutdown(self, signal=None):
        """
        Cleanup on exit.
        """
        if signal:
            self.logger.info(f"Received exit signal {signal.name}...")

        # Stop all components
        for component in self.components:
            component.stop()

        # Cancel all tasks
        tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        self.logger.info(f"Cancelling {len(tasks)} tasks...")

        [task.cancel() for task in tasks]
        await asyncio.gather(*tasks, return_exceptions=True)
        self.loop.stop()
