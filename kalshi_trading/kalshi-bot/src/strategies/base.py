from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bot import BotContext

class Component(ABC):
    """
    Base class for anything that plugs into the Bot.
    """

    def __init__(self):
        self.ctx: 'BotContext' = None
        self.running = False

    @abstractmethod
    async def run(self):
        """
        Main loop. Bot calls this as an async task.
        Override this to implement your component logic.
        """
        pass

    def stop(self):
        """
        Signal this component to stop gracefully.
        """
        self.running = False


class Strategy(Component):
    """
    Base class for components that emit trade signals.
    """

    async def subscribe(self, tickers: list[str]):
        """
        Subscribe to market data for given tickers.
        """
        await self.ctx.subscribe(tickers)

    async def signal(self, ticker: str, *, side: str, buy: int, sell: int, count: int):
        """
        Emit a trade signal to the Bot.

        Args:
            ticker: Market ticker
            side: "yes" or "no"
            buy: Buy price in cents
            sell: Sell price in cents
            count: Number of contracts
        """
        await self.ctx.signal(ticker, side=side, buy=buy, sell=sell, count=count)
