"""
Simplified Weather Betting Strategy

Runs once per day around 11 AM:
1. Get ensemble prediction for today
2. Evaluate all available markets
3. Place bets using Kelly criterion
4. Monitor 5-minute observations throughout day
5. Exit YES positions when temp crosses threshold

Optimized for reliability and simplicity.
"""
import asyncio
import logging
import math
import subprocess
import sys
import time
from datetime import datetime, timedelta
from typing import Set, Dict, Optional, Tuple
from pathlib import Path
import numpy as np
from scipy import stats

from src.strategies.base import Strategy
from src.utils.frontend_logger import FrontendLogger
from src.utils.kelly_criterion import calculate_bet_size, calculate_contract_count


class SimplifiedWeatherStrategy(Strategy):
    """
    Simplified weather betting strategy.

    - Runs prediction ONCE per day at 11 AM
    - Places all bets based on that prediction
    - Monitors temp every 5 minutes and exits on threshold crosses
    - Comprehensive logging for frontend
    """

    def __init__(
        self,
        location: str = "DEN",
        prediction_hour: int = 11,  # 11 AM
        nws_poll_interval_seconds: int = 300,  # 5 minutes
        min_edge: float = 0.05,  # 5% minimum edge
        kelly_multiplier: float = 0.25,  # Quarter-Kelly for safety
        max_bet_per_market_cents: int = 200,  # Max $2 per market
        verbosity: int = 1
    ):
        """
        Args:
            location: Location code (e.g., "DEN" for Denver)
            prediction_hour: Hour of day to run prediction (0-23, default 11 = 11 AM)
            nws_poll_interval_seconds: Seconds between NWS polls (default 300 = 5 min)
            min_edge: Minimum edge required to bet (0-1)
            kelly_multiplier: Kelly fraction (0.25 = quarter-Kelly)
            max_bet_per_market_cents: Max bet per market in cents
            verbosity: Logging level (0=minimal, 1=normal, 2=verbose)
        """
        super().__init__()
        self.location = location
        self.prediction_hour = prediction_hour
        self.nws_poll_interval = nws_poll_interval_seconds
        self.min_edge = min_edge
        self.kelly_multiplier = kelly_multiplier
        self.max_bet_per_market_cents = max_bet_per_market_cents
        self.verbosity = verbosity

        # State
        self.prediction_run_today = False
        self.current_prediction: Optional[Tuple[float, float]] = None  # (mu, sigma)
        self.target_date: Optional[str] = None
        self.active_positions: Dict[str, dict] = {}  # ticker -> position data

        # Paths
        self.project_root = Path(__file__).parent.parent.parent.parent.parent
        self.predict_script = self.project_root / "kalshi_trading" / "scripts" / "predict_today.py"

        # Frontend logger
        self.frontend_logger = FrontendLogger(
            data_dir=str(self.project_root / "kalshi_trading" / "kalshi-bot" / "frontend_data")
        )

        self.logger = logging.getLogger(f"SimpleWeatherStrategy[{location}]")

        # Log initial config
        self._log_config()

    def _log_config(self):
        """Log current configuration for frontend."""
        config = {
            "location": self.location,
            "prediction_hour": self.prediction_hour,
            "nws_poll_interval_seconds": self.nws_poll_interval,
            "min_edge": self.min_edge,
            "kelly_multiplier": self.kelly_multiplier,
            "max_bet_per_market_cents": self.max_bet_per_market_cents,
        }
        self.frontend_logger.update_config(config)

    async def run(self):
        """
        Main strategy loop.
        """
        self.running = True

        if self.ctx.verbosity >= 1:
            self.logger.info(
                f"🤖 Simplified Weather Bot Started. "
                f"Will run prediction at {self.prediction_hour}:00 and monitor throughout day."
            )

        # Run two concurrent tasks
        prediction_task = asyncio.create_task(self._daily_prediction_loop())
        monitoring_task = asyncio.create_task(self._monitoring_loop())

        try:
            await asyncio.gather(prediction_task, monitoring_task)
        except asyncio.CancelledError:
            self.logger.info("Strategy cancelled.")
        except Exception as e:
            self.logger.error(f"Strategy failed: {e}", exc_info=True)

    async def _daily_prediction_loop(self):
        """
        Waits until prediction hour each day, then runs prediction and places bets.
        Uses Denver time (MST/MDT) since weather is in Denver.
        """
        while self.running:
            try:
                # Get current time in Denver (UTC-7 MST or UTC-6 MDT)
                from datetime import timezone
                import time as time_module

                # Denver is UTC-7 (MST) or UTC-6 (MDT)
                # For simplicity, use UTC-7 (MST) - works for winter
                # TODO: Handle daylight saving time properly
                denver_offset = timedelta(hours=-7)
                denver_tz = timezone(denver_offset)
                current_time = datetime.now(denver_tz)
                current_hour = current_time.hour

                # Check if we should run prediction
                should_run = (
                    current_hour >= self.prediction_hour and
                    not self.prediction_run_today
                )

                if should_run:
                    self.logger.info(f"⏰ {current_hour}:00 MST - Running daily prediction...")
                    await self._run_prediction_and_place_bets()
                    self.prediction_run_today = True

                # Reset flag at midnight Denver time
                if current_hour == 0 and self.prediction_run_today:
                    self.prediction_run_today = False
                    self.logger.info("🌅 New day (Denver time) - reset prediction flag")

                # Sleep for 1 minute before checking again
                await asyncio.sleep(60)

            except Exception as e:
                self.logger.error(f"Prediction loop error: {e}", exc_info=True)
                await asyncio.sleep(60)

    async def _monitoring_loop(self):
        """
        Polls NWS observations and exits positions when temp crosses thresholds.
        """
        while self.running:
            try:
                await self._check_temperature_thresholds()
                await asyncio.sleep(self.nws_poll_interval)

            except Exception as e:
                self.logger.error(f"Monitoring loop error: {e}", exc_info=True)
                await asyncio.sleep(30)

    async def _run_prediction_and_place_bets(self):
        """
        Run ensemble prediction and place all bets for the day.
        """
        # Step 1: Run ensemble prediction
        prediction_result = await self._run_ensemble_prediction()
        if prediction_result is None:
            self.logger.error("❌ Prediction failed, skipping betting for today")
            return

        mu, sigma, target_date = prediction_result
        self.current_prediction = (mu, sigma)
        self.target_date = target_date

        self.logger.info(
            f"✅ Prediction: {target_date} → μ={mu:.1f}°F, σ={sigma:.1f}°F"
        )

        # Log prediction for frontend
        self.frontend_logger.log_prediction(
            target_date=target_date,
            mu=mu,
            sigma=sigma
        )

        # Step 2: Fetch weather markets
        markets = await self._fetch_weather_markets(target_date)
        if not markets:
            self.logger.warning(f"⚠️  No weather markets found for {target_date}")
            return

        self.logger.info(f"📊 Found {len(markets)} markets for {target_date}")

        # Step 3: Evaluate and place bets on all markets
        for market in markets:
            await self._evaluate_and_bet(market, mu, sigma)

        self.logger.info(f"✅ Betting complete. Placed {len(self.active_positions)} positions.")

        # Update active positions for frontend
        self._update_frontend_positions()

    async def _run_ensemble_prediction(self) -> Optional[Tuple[float, float, str]]:
        """
        Run predict_today.py and parse output.
        Returns (mu, sigma, target_date) or None on failure.
        """
        try:
            result = subprocess.run(
                [sys.executable, str(self.predict_script)],
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                timeout=120
            )

            if result.returncode != 0:
                self.logger.error(f"Prediction script failed: {result.stderr}")
                return None

            # Parse output
            # Expected format:
            # 📈 Prediction for 2025-12-06:
            #    Ensemble μ = 46.6°F
            #    Ensemble σ = 2.3°F

            output = result.stdout
            lines = output.strip().split('\n')

            target_date = None
            mu = None
            sigma = None

            for line in lines:
                # Extract date from "Prediction for 2025-12-06:"
                if "Prediction for" in line:
                    try:
                        parts = line.split("Prediction for")
                        if len(parts) > 1:
                            # Remove emoji, colon, whitespace
                            target_date = parts[1].strip().rstrip(':').strip()
                    except Exception as e:
                        self.logger.debug(f"Failed to parse date from line: {line}")

                # Extract mu from "Ensemble μ = 46.6°F"
                if "Ensemble μ" in line or "Ensemble mu" in line:
                    try:
                        # Split on = and take the part after
                        if "=" in line:
                            value_part = line.split("=")[1].strip()
                            # Remove °F and any whitespace
                            mu_str = value_part.replace("°F", "").strip()
                            mu = float(mu_str)
                    except (IndexError, ValueError) as e:
                        self.logger.debug(f"Failed to parse mu from line: {line}")

                # Extract sigma from "Ensemble σ = 2.3°F"
                if "Ensemble σ" in line or "Ensemble sigma" in line:
                    try:
                        if "=" in line:
                            value_part = line.split("=")[1].strip()
                            sigma_str = value_part.replace("°F", "").strip()
                            sigma = float(sigma_str)
                    except (IndexError, ValueError) as e:
                        self.logger.debug(f"Failed to parse sigma from line: {line}")

            if mu is None or sigma is None or target_date is None:
                self.logger.error(f"Could not parse prediction output (mu={mu}, sigma={sigma}, date={target_date})")
                if self.ctx.verbosity >= 2:
                    self.logger.error(f"Full output:\n{output}")
                return None

            return (mu, sigma, target_date)

        except subprocess.TimeoutExpired:
            self.logger.error("Prediction script timed out")
            return None
        except Exception as e:
            self.logger.error(f"Failed to run prediction: {e}", exc_info=True)
            return None

    async def _fetch_weather_markets(self, target_date: str) -> list:
        """
        Fetch all weather markets for target date.

        Kalshi format:
        - Series: KXHIGHDEN (for Denver high temp)
        - Market: KXHIGHDEN-25DEC06-B47.5
        """
        markets = []
        cursor = None

        try:
            # Use correct Kalshi series ticker
            series_ticker = "KXHIGHDEN"  # Denver high temperature series

            # Convert target_date to Kalshi format
            # "2025-12-06" -> "25DEC06"
            from datetime import datetime
            date_obj = datetime.strptime(target_date, "%Y-%m-%d")
            kalshi_date = date_obj.strftime("%y%b%d").upper()  # "25DEC06"

            if self.ctx.verbosity >= 2:
                self.logger.info(f"Fetching markets for series={series_ticker}, date={kalshi_date}")

            while True:
                response = await self.ctx.client.get_markets(
                    series_ticker=series_ticker,
                    status="open",  # Only open markets
                    limit=1000,
                    cursor=cursor
                )

                for market in response.get("markets", []):
                    ticker = market.get("ticker", "")

                    # Check if market is for target date
                    # Example: KXHIGHDEN-25DEC06-B47.5 contains "25DEC06"
                    if kalshi_date in ticker:
                        markets.append(market)

                cursor = response.get("cursor")
                if not cursor:
                    break

            return markets

        except Exception as e:
            self.logger.error(f"Failed to fetch markets: {e}", exc_info=True)
            return []

    async def _evaluate_and_bet(self, market: dict, mu: float, sigma: float):
        """
        Evaluate market and place bet if edge exists.
        Uses Kelly criterion for position sizing.
        """
        ticker = market.get("ticker")

        # Parse threshold
        threshold = self._parse_threshold(ticker)
        if threshold is None:
            return

        # Calculate probabilities for bracket/range markets
        # Kalshi temperature markets are bracketed: B49.5 represents the range [49°F, 50°F]
        # - YES wins if final temp is in the range
        # - NO wins if final temp is outside the range
        # Pattern: BXX.5 represents range [XX, XX+1] (e.g., B47.5 = [47, 48])
        lower_bound = math.floor(threshold)
        upper_bound = lower_bound + 1

        # Probability that temp falls in this 1°F bracket
        prob_yes = stats.norm.cdf(upper_bound, loc=mu, scale=sigma) - stats.norm.cdf(lower_bound, loc=mu, scale=sigma)
        prob_no = 1 - prob_yes

        # Get prices - Kalshi API provides ask prices for buying
        # yes_ask = price to BUY YES
        # no_ask = price to BUY NO
        yes_ask = market.get("yes_ask")
        no_ask = market.get("no_ask")

        # Fallback to yes_price/no_price if ask not available
        if yes_ask is None:
            yes_ask = market.get("yes_price")
        if no_ask is None:
            no_ask = market.get("no_price")

        if yes_ask is None or no_ask is None:
            if self.ctx.verbosity >= 2:
                self.logger.warning(f"No price data for {ticker}")
            return

        # Calculate edges
        edge_yes = prob_yes - (yes_ask / 100.0)
        edge_no = prob_no - (no_ask / 100.0)

        # Determine best side
        best_side = None
        best_edge = 0
        best_price = 0
        best_prob = 0

        if edge_yes >= self.min_edge and edge_yes > edge_no:
            best_side = "yes"
            best_edge = edge_yes
            best_price = yes_ask
            best_prob = prob_yes
        elif edge_no >= self.min_edge and edge_no > edge_yes:
            best_side = "no"
            best_edge = edge_no
            best_price = no_ask
            best_prob = prob_no

        if not best_side:
            # Log skip decision
            self.frontend_logger.log_signal(
                ticker=ticker,
                side="n/a",
                threshold=threshold,
                model_prob=prob_yes,
                market_prob=yes_ask / 100.0,
                edge=max(edge_yes, edge_no),
                kelly_fraction=0,
                bet_size_cents=0,
                count=0,
                decision="NO_EDGE"
            )
            return

        # Calculate Kelly bet size
        # Get available capital from risk manager
        available_capital = self.ctx.trader.risk_manager.available_capital_cents()

        bet_size_cents, kelly_fraction = calculate_bet_size(
            model_prob=best_prob,
            market_price_cents=best_price,
            available_capital_cents=available_capital,
            kelly_multiplier=self.kelly_multiplier,
            max_bet_cents=self.max_bet_per_market_cents
        )

        if bet_size_cents == 0:
            self.frontend_logger.log_signal(
                ticker=ticker,
                side=best_side,
                threshold=threshold,
                model_prob=best_prob,
                market_prob=best_price / 100.0,
                edge=best_edge,
                kelly_fraction=kelly_fraction,
                bet_size_cents=0,
                count=0,
                decision="KELLY_ZERO"
            )
            return

        # Calculate contract count
        count = calculate_contract_count(bet_size_cents, best_price)

        if count == 0:
            return

        # Log signal
        self.frontend_logger.log_signal(
            ticker=ticker,
            side=best_side,
            threshold=threshold,
            model_prob=best_prob,
            market_prob=best_price / 100.0,
            edge=best_edge,
            kelly_fraction=kelly_fraction,
            bet_size_cents=bet_size_cents,
            count=count,
            decision="BUY"
        )

        if self.ctx.verbosity >= 1:
            self.logger.info(
                f"📊 BUY {best_side.upper()}: {ticker} @ {best_price}¢ "
                f"(edge={best_edge:.1%}, Kelly={kelly_fraction:.2%}, {count} contracts)"
            )

        # Track position
        self.active_positions[ticker] = {
            "threshold": threshold,
            "side": best_side,
            "entry_price": best_price,
            "count": count,
            "entry_time": time.time()
        }

        # Place order
        sell_price = min(99, best_price + 15)
        await self.signal(
            ticker,
            side=best_side,
            buy=best_price,
            sell=sell_price,
            count=count
        )

    def _parse_threshold(self, ticker: str) -> Optional[float]:
        """
        Parse threshold from Kalshi ticker.

        Format: KXHIGHDEN-25DEC06-B47.5
        - B47.5 means threshold is 47.5°F
        - B = "Below" (NO wins if temp < threshold, YES wins if temp >= threshold)
        """
        try:
            parts = ticker.split('-')
            for part in parts:
                # Look for part starting with 'B' followed by number
                if part.startswith('B') and len(part) > 1:
                    threshold_str = part[1:]  # Remove 'B' prefix
                    return float(threshold_str)
            return None
        except (ValueError, IndexError):
            return None

    async def _check_temperature_thresholds(self):
        """
        Poll NWS and exit YES positions if temp crosses threshold.
        """
        if not self.active_positions:
            return

        # Get current temp
        current_temp = await self._get_current_temperature()
        if current_temp is None:
            return

        # Log observation for frontend
        self.frontend_logger.log_observation(current_temp)

        if self.ctx.verbosity >= 2:
            self.logger.info(f"🌡️  Current temp: {current_temp:.1f}°F")

        # Check for threshold crosses
        positions_to_exit = []
        for ticker, pos_data in self.active_positions.items():
            threshold = pos_data["threshold"]
            side = pos_data["side"]

            # Only exit YES positions on threshold cross
            if side == "yes" and current_temp >= threshold:
                positions_to_exit.append((ticker, current_temp, threshold, pos_data))

        # Exit positions
        for ticker, current_temp, threshold, pos_data in positions_to_exit:
            if self.ctx.verbosity >= 1:
                self.logger.info(
                    f"🚨 THRESHOLD CROSSED: {ticker} - "
                    f"Temp {current_temp:.1f}°F >= {threshold}°F - SELLING"
                )

            await self._exit_position(ticker, pos_data, "THRESHOLD_CROSSED")

        # Update frontend positions
        if positions_to_exit:
            self._update_frontend_positions()

    async def _exit_position(self, ticker: str, pos_data: dict, exit_reason: str):
        """Exit a position and log to frontend."""
        try:
            # Get current position from portfolio
            positions_response = await self.ctx.client.get_positions()
            positions_list = positions_response.get("market_positions", [])

            position_qty = 0
            for pos in positions_list:
                if pos.get("ticker") == ticker:
                    position_qty = pos.get("position", 0)
                    break

            if position_qty > 0:
                # Place market sell order
                await self.ctx.client.place_order(
                    ticker=ticker,
                    action="sell",
                    side=pos_data["side"],
                    count=position_qty,
                    type="limit",
                    price=1  # Market exit
                )

                if self.ctx.verbosity >= 1:
                    self.logger.info(f"✅ Exit order placed: {ticker}")

                # Log position closure
                exit_time = time.time()
                realized_pnl = (99 - pos_data["entry_price"]) * position_qty  # Approximate

                self.frontend_logger.log_position_closed(
                    ticker=ticker,
                    side=pos_data["side"],
                    threshold=pos_data["threshold"],
                    entry_price=pos_data["entry_price"],
                    exit_price=1,  # Market exit
                    count=position_qty,
                    entry_time=pos_data["entry_time"],
                    exit_time=exit_time,
                    realized_pnl_cents=realized_pnl,
                    exit_reason=exit_reason
                )

            # Remove from active positions
            self.active_positions.pop(ticker, None)

        except Exception as e:
            self.logger.error(f"Failed to exit {ticker}: {e}", exc_info=True)

    def _update_frontend_positions(self):
        """Update frontend with current active positions."""
        positions = []
        for ticker, pos_data in self.active_positions.items():
            positions.append({
                "ticker": ticker,
                "side": pos_data["side"],
                "threshold": pos_data["threshold"],
                "entry_price": pos_data["entry_price"],
                "entry_time": pos_data["entry_time"],
                "count": pos_data["count"],
                "current_price": 0,  # Would need to query market
                "unrealized_pnl_cents": 0  # Would need current price
            })

        self.frontend_logger.update_active_positions(positions)

    async def _get_current_temperature(self) -> Optional[float]:
        """Get current temp from NWS."""
        try:
            import sys
            sys.path.insert(0, str(self.project_root))
            from forecast_fetcher import ForecastManager

            manager = ForecastManager(
                station_lat=39.8561,
                station_lon=-104.6737,
                station_id="KDEN"
            )

            obs = manager.get_current_observation()
            if obs is None:
                return None

            return obs['temperature_f']

        except Exception as e:
            self.logger.error(f"Failed to get temp: {e}", exc_info=True)
            return None
