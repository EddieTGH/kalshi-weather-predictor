import asyncio
import logging
import subprocess
import sys
import os
import time
from datetime import datetime, timedelta
from typing import Set, Dict, Optional, Tuple
from pathlib import Path
import numpy as np
from scipy import stats

from src.strategies.base import Strategy


class WeatherStrategy(Strategy):
    """
    Weather prediction betting strategy that:
    1. Periodically runs ensemble model to predict temperature
    2. Calculates probabilities for temperature range markets
    3. Places/adjusts bets based on edge
    4. Monitors NWS 5-minute observations for threshold crossings
    5. Sells YES positions immediately when temp exceeds threshold
    """

    def __init__(
        self,
        location: str = "DEN",
        prediction_interval_hours: int = 1,
        nws_poll_interval_seconds: int = 300,  # 5 minutes
        min_edge: float = 0.05,  # Minimum 5% edge to place bet
        max_position_size_cents: int = 100,  # Max $1.00 per position
        verbosity: int = 1
    ):
        """
        Args:
            location: Location code (e.g., "DEN" for Denver)
            prediction_interval_hours: How often to run predictions (hours)
            nws_poll_interval_seconds: How often to poll NWS observations (seconds)
            min_edge: Minimum edge required to place bet (0-1)
            max_position_size_cents: Maximum bet size per market in cents
            verbosity: Logging verbosity (0=minimal, 1=normal, 2=verbose)
        """
        super().__init__()
        self.location = location
        self.prediction_interval = prediction_interval_hours * 3600  # Convert to seconds
        self.nws_poll_interval = nws_poll_interval_seconds
        self.min_edge = min_edge
        self.max_position_size_cents = max_position_size_cents
        self.verbosity = verbosity

        # State tracking
        self.last_prediction_time: float = 0
        self.last_nws_check_time: float = 0
        self.current_prediction: Optional[Tuple[float, float]] = None  # (mu, sigma)
        self.target_date: Optional[str] = None  # Date we're predicting for
        self.seen_tickers: Set[str] = set()
        self.active_positions: Dict[str, dict] = {}  # ticker -> {threshold, side, ...}

        # Paths
        self.project_root = Path(__file__).parent.parent.parent.parent.parent
        self.predict_script = self.project_root / "kalshi_trading" / "scripts" / "predict_today.py"

        self.logger = logging.getLogger(f"WeatherStrategy[{location}]")

    async def run(self):
        """
        Main strategy loop. Runs two concurrent tasks:
        1. Prediction task: Periodically runs ensemble and updates positions
        2. Monitoring task: Polls NWS observations and exits positions at thresholds
        """
        self.running = True

        if self.ctx.verbosity >= 1:
            self.logger.info(
                f"Started. location={self.location}, "
                f"prediction_interval={self.prediction_interval/3600:.1f}h, "
                f"nws_poll_interval={self.nws_poll_interval}s"
            )

        # Run both tasks concurrently
        prediction_task = asyncio.create_task(self._prediction_loop())
        monitoring_task = asyncio.create_task(self._monitoring_loop())

        try:
            await asyncio.gather(prediction_task, monitoring_task)
        except asyncio.CancelledError:
            self.logger.info("Strategy cancelled.")
        except Exception as e:
            self.logger.error(f"Strategy failed: {e}", exc_info=True)

    async def _prediction_loop(self):
        """
        Periodically runs ensemble prediction and updates betting positions.
        """
        while self.running:
            try:
                current_time = time.time()

                # Check if it's time to run prediction
                if current_time - self.last_prediction_time >= self.prediction_interval:
                    await self._run_prediction_cycle()
                    self.last_prediction_time = current_time

                # Sleep until next prediction
                await asyncio.sleep(60)  # Check every minute

            except Exception as e:
                self.logger.error(f"Prediction loop error: {e}", exc_info=True)
                await asyncio.sleep(60)

    async def _monitoring_loop(self):
        """
        Polls NWS observations and exits positions when temperature crosses thresholds.
        """
        while self.running:
            try:
                current_time = time.time()

                # Check if it's time to poll NWS
                if current_time - self.last_nws_check_time >= self.nws_poll_interval:
                    await self._check_temperature_thresholds()
                    self.last_nws_check_time = current_time

                # Sleep until next check
                await asyncio.sleep(30)  # Check every 30 seconds

            except Exception as e:
                self.logger.error(f"Monitoring loop error: {e}", exc_info=True)
                await asyncio.sleep(30)

    async def _run_prediction_cycle(self):
        """
        Run ensemble prediction and update betting positions.
        """
        if self.ctx.verbosity >= 1:
            self.logger.info("Running ensemble prediction...")

        # Run prediction script
        prediction_result = await self._run_ensemble_prediction()
        if prediction_result is None:
            self.logger.error("Prediction failed, skipping cycle.")
            return

        mu, sigma, target_date = prediction_result
        self.current_prediction = (mu, sigma)
        self.target_date = target_date

        if self.ctx.verbosity >= 1:
            self.logger.info(
                f"Prediction for {target_date}: μ={mu:.1f}°F, σ={sigma:.1f}°F"
            )

        # Fetch weather markets for target date
        markets = await self._fetch_weather_markets(target_date)
        if not markets:
            self.logger.warning(f"No weather markets found for {target_date}")
            return

        if self.ctx.verbosity >= 1:
            self.logger.info(f"Found {len(markets)} weather markets for {target_date}")

        # Calculate probabilities and emit signals
        for market in markets:
            await self._evaluate_market(market, mu, sigma)

    async def _run_ensemble_prediction(self) -> Optional[Tuple[float, float, str]]:
        """
        Run the ensemble prediction script and parse output.
        Returns (mu, sigma, target_date) or None on failure.
        """
        try:
            # Run prediction script
            result = subprocess.run(
                [sys.executable, str(self.predict_script)],
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode != 0:
                self.logger.error(f"Prediction script failed: {result.stderr}")
                return None

            # Parse output
            # Expected format:
            # "Prediction for 2025-12-06:"
            # "Enhanced XGBoost: 45.2°F"
            # "Optuna Transformer: 43.1°F"
            # "Ensemble: μ=44.1°F, σ=1.5°F"

            output = result.stdout
            lines = output.strip().split('\n')

            target_date = None
            mu = None
            sigma = None

            for line in lines:
                if "Prediction for" in line:
                    # Extract date
                    parts = line.split("Prediction for")
                    if len(parts) > 1:
                        target_date = parts[1].strip().rstrip(':')

                if "Ensemble:" in line and "μ=" in line and "σ=" in line:
                    # Extract mu and sigma
                    # Format: "Ensemble: μ=44.1°F, σ=1.5°F"
                    try:
                        mu_part = line.split("μ=")[1].split("°F")[0]
                        sigma_part = line.split("σ=")[1].split("°F")[0]
                        mu = float(mu_part)
                        sigma = float(sigma_part)
                    except (IndexError, ValueError) as e:
                        self.logger.error(f"Failed to parse ensemble output: {e}")
                        continue

            if mu is None or sigma is None or target_date is None:
                self.logger.error(f"Could not parse prediction output: {output}")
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
        Fetch weather markets for the target date.
        Weather markets typically have tickers like:
        - HIGHTEMP-DEN-2025-12-06-T45
        - HIGHTEMP-DEN-2025-12-06-T50
        Returns list of market dicts.
        """
        markets = []
        cursor = None

        try:
            # Search for high temperature markets for our location and date
            # Format: HIGHTEMP-{location}-{date}
            series_prefix = f"HIGHTEMP-{self.location}"

            while True:
                response = await self.ctx.client.get_markets(
                    series_ticker=series_prefix,
                    limit=1000,
                    cursor=cursor
                )

                for market in response.get("markets", []):
                    ticker = market.get("ticker", "")

                    # Filter by date in ticker
                    if target_date in ticker and market.get("status") == "active":
                        markets.append(market)

                cursor = response.get("cursor")
                if not cursor:
                    break

            return markets

        except Exception as e:
            self.logger.error(f"Failed to fetch weather markets: {e}", exc_info=True)
            return []

    async def _evaluate_market(self, market: dict, mu: float, sigma: float):
        """
        Evaluate a market and emit signal if there's positive edge.
        Uses normal distribution CDF to calculate probabilities.
        Considers both YES and NO positions.
        """
        ticker = market.get("ticker")

        # Skip if already traded
        if ticker in self.seen_tickers:
            return

        # Parse threshold from ticker
        # Expected format: HIGHTEMP-DEN-2025-12-06-T{threshold}
        threshold = self._parse_threshold_from_ticker(ticker)
        if threshold is None:
            return

        # Calculate probabilities
        # P(temp >= threshold) for YES
        prob_yes = 1 - stats.norm.cdf(threshold, loc=mu, scale=sigma)
        # P(temp < threshold) for NO
        prob_no = stats.norm.cdf(threshold, loc=mu, scale=sigma)

        # Get market prices
        yes_ask = market.get("yes_ask")
        no_ask = market.get("no_ask")

        if yes_ask is None or no_ask is None:
            return

        # Calculate edges for both sides
        # Edge = model_probability - market_price
        edge_yes = prob_yes - (yes_ask / 100.0)
        edge_no = prob_no - (no_ask / 100.0)

        if self.ctx.verbosity >= 2:
            self.logger.info(
                f"{ticker}: threshold={threshold}°F, "
                f"YES: model={prob_yes:.3f}, market={yes_ask/100:.3f}, edge={edge_yes:.3f} | "
                f"NO: model={prob_no:.3f}, market={no_ask/100:.3f}, edge={edge_no:.3f}"
            )

        # Determine best side to trade (if any)
        best_side = None
        best_edge = 0
        best_price = 0

        if edge_yes >= self.min_edge and edge_yes > edge_no:
            best_side = "yes"
            best_edge = edge_yes
            best_price = yes_ask
        elif edge_no >= self.min_edge and edge_no > edge_yes:
            best_side = "no"
            best_edge = edge_no
            best_price = no_ask

        # Only bet if we found positive edge
        if best_side:
            # Calculate position size (scale with edge)
            position_value_cents = min(self.max_position_size_cents,
                                      int(best_edge * 200))  # Scale with edge

            # Calculate contract count
            count = max(1, position_value_cents // best_price)

            if self.ctx.verbosity >= 1:
                self.logger.info(
                    f"📊 SIGNAL: {ticker} - {best_side.upper()} @ {best_price}¢ "
                    f"(edge={best_edge:.1%}, {count} contracts)"
                )

            # Mark as seen and emit signal
            self.seen_tickers.add(ticker)
            self.active_positions[ticker] = {
                "threshold": threshold,
                "side": best_side,
                "entry_price": best_price,
                "count": count
            }

            # Emit signal with sell price 10-20¢ above buy
            sell_price = min(99, best_price + 15)

            await self.signal(
                ticker,
                side=best_side,
                buy=best_price,
                sell=sell_price,
                count=count
            )

    def _parse_threshold_from_ticker(self, ticker: str) -> Optional[float]:
        """
        Parse temperature threshold from ticker.
        Expected format: HIGHTEMP-DEN-2025-12-06-T{threshold}
        Returns threshold in °F or None if parsing fails.
        """
        try:
            # Split by '-' and find the part starting with 'T'
            parts = ticker.split('-')
            for part in parts:
                if part.startswith('T') and len(part) > 1:
                    threshold_str = part[1:]  # Remove 'T' prefix
                    return float(threshold_str)
            return None
        except (ValueError, IndexError):
            return None

    async def _check_temperature_thresholds(self):
        """
        Poll NWS observations and exit positions if temp crosses threshold.

        Strategy:
        - YES positions: Sell when temp >= threshold to lock in profit
        - NO positions: Hold if temp crosses (don't lock in losses)
        """
        if not self.active_positions:
            return

        # Get current temperature from NWS
        current_temp = await self._get_current_temperature()
        if current_temp is None:
            return

        if self.ctx.verbosity >= 2:
            self.logger.info(f"Current temp: {current_temp}°F")

        # Check each active position
        positions_to_exit = []
        for ticker, pos_data in self.active_positions.items():
            threshold = pos_data["threshold"]
            side = pos_data["side"]

            # Only exit YES positions when threshold is crossed
            # This locks in profit before market resolves
            # NO positions are held (don't want to lock in losses)
            if side == "yes" and current_temp >= threshold:
                positions_to_exit.append((ticker, current_temp, threshold, pos_data))

        # Exit positions
        for ticker, current_temp, threshold, pos_data in positions_to_exit:
            if self.ctx.verbosity >= 1:
                self.logger.info(
                    f"🚨 THRESHOLD CROSSED: {ticker} - "
                    f"Current temp {current_temp}°F >= {threshold}°F - SELLING NOW"
                )

            # Get current holdings for this ticker
            try:
                # Query portfolio to find actual position
                positions_response = await self.ctx.client.get_positions()
                positions_list = positions_response.get("market_positions", [])

                # Find position for this ticker
                position_qty = 0
                for pos in positions_list:
                    if pos.get("ticker") == ticker:
                        position_qty = pos.get("position", 0)
                        break

                if position_qty > 0:
                    # Place immediate sell order at market (1 cent for quick exit)
                    if self.ctx.verbosity >= 1:
                        self.logger.info(f"Selling {position_qty} contracts at market price")

                    await self.ctx.client.place_order(
                        ticker=ticker,
                        action="sell",
                        side=side,
                        count=position_qty,
                        type="limit",
                        price=1  # Sell at 1 cent for immediate exit
                    )

                    if self.ctx.verbosity >= 1:
                        self.logger.info(f"✓ Exit order placed for {ticker}")
                else:
                    if self.ctx.verbosity >= 1:
                        self.logger.info(f"No position found for {ticker} (already sold?)")

                # Remove from active positions tracking
                self.active_positions.pop(ticker, None)

            except Exception as e:
                self.logger.error(f"Failed to exit position {ticker}: {e}", exc_info=True)

    async def _get_current_temperature(self) -> Optional[float]:
        """
        Get current temperature from NWS observations.
        Returns temperature in °F or None on failure.
        """
        try:
            # Import forecast_fetcher to get observations
            import sys
            sys.path.insert(0, str(self.project_root))
            from forecast_fetcher import ForecastManager

            # Initialize forecast manager for Denver
            manager = ForecastManager(
                station_lat=39.8561,
                station_lon=-104.6737,
                station_id="KDEN"
            )

            # Get current observation
            obs = manager.get_current_observation()
            if obs is None:
                return None

            return obs['temperature_f']

        except Exception as e:
            self.logger.error(f"Failed to get current temperature: {e}", exc_info=True)
            return None
