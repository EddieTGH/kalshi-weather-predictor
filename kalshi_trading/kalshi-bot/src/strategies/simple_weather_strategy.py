"""
Simplified Weather Betting Strategy

Runs once per day around 11 AM:
1. Get ensemble prediction for today
2. Evaluate all available markets using integer PMF
3. Calculate EV and place bets using Kelly criterion
4. Monitor 5-minute observations throughout day
5. Exit positions when temp crosses thresholds

Optimized for reliability and simplicity.
"""
import asyncio
import logging
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from typing import Set, Dict, Optional, Tuple, List
from pathlib import Path
import numpy as np
from scipy import stats

from src.strategies.base import Strategy
from src.utils.frontend_logger import FrontendLogger
from src.utils.kelly_criterion import calculate_contract_count
_K_MIN = -30
_K_MAX = 130

class SimplifiedWeatherStrategy(Strategy):
    """
    Simplified weather betting strategy with integer PMF and EV-based decisions.

    - Runs prediction ONCE per day at 11 AM
    - Converts forecast to integer PMF (assumes integer settlement temps)
    - Computes market-implied probabilities from bid/ask spreads
    - Makes buy decisions based on EV threshold AND relative margin
    - Uses fractional Kelly with cap for position sizing
    - Monitors temp every 5 minutes and exits on threshold crosses
    - Comprehensive logging for frontend
    """

    def __init__(
        self,
        location: str = "DEN",
        prediction_hour: int = 11,  # 11 AM
        prediction_window_end: int = 16,  # 4 PM (latest hour to allow predictions)
        nws_poll_interval_seconds: int = 300,  # 5 minutes
        portfolio_update_interval_seconds: int = 900,  # 15 minutes for MTM updates
        min_ev: float = 0.01,  # Minimum EV to consider trade (1¢ per $1)
        rel_margin: float = 0.02,  # Model prob must exceed market prob by this (2%)
        kelly_frac: float = 0.5,  # Fraction of full Kelly (0.5 = half-Kelly)
        f_cap: float = 0.02,  # Max fraction of bankroll per trade (2%)
        enable_market_normalization: bool = False,  # Normalize market probs (default OFF)
        max_bet_per_market_cents: int = 200,  # Hard cap per market ($2)
        take_profit_cents: int = 15,  # Auto take-profit at +X cents (default 15¢)
        verbosity: int = 1
    ):
        """
        Args:
            location: Location code (e.g., "DEN" for Denver)
            prediction_hour: Hour of day to run prediction (0-23, default 11 = 11 AM)
            prediction_window_end: Latest hour to allow predictions (default 16 = 4 PM)
            nws_poll_interval_seconds: Seconds between NWS polls (default 300 = 5 min)
            portfolio_update_interval_seconds: Seconds between portfolio MTM updates (default 900 = 15 min)
            min_ev: Minimum expected value to place trade (e.g., 0.01 = 1¢ per $1)
            rel_margin: Model prob must exceed market reference prob by this amount
            kelly_frac: Fraction of full Kelly to use (0.5 = half-Kelly recommended)
            f_cap: Max fraction of bankroll per single trade (e.g., 0.02 = 2%)
            enable_market_normalization: If True, normalize market probs for rel_margin check
            max_bet_per_market_cents: Hard dollar cap per market
            take_profit_cents: Auto sell at entry_price + X cents (default 15¢)
            verbosity: Logging level (0=minimal, 1=normal, 2=verbose)
        """
        super().__init__()
        self.location = location
        self.prediction_hour = prediction_hour
        self.prediction_window_end = prediction_window_end
        self.nws_poll_interval = nws_poll_interval_seconds
        self.portfolio_update_interval = portfolio_update_interval_seconds
        self.min_ev = min_ev
        self.rel_margin = rel_margin
        self.kelly_frac = kelly_frac
        self.f_cap = f_cap
        self.enable_market_normalization = enable_market_normalization
        self.max_bet_per_market_cents = max_bet_per_market_cents
        self.take_profit_cents = take_profit_cents
        self.verbosity = verbosity

        # State
        self.prediction_run_today = False
        self.current_prediction: Optional[Tuple[float, float]] = None  # (mu, sigma)
        self.target_date: Optional[str] = None
        self.active_positions: Dict[str, dict] = {}  # ticker -> position data
        self.integer_pmf: Dict[int, float] = {}  # k -> P(K=k)
        self.last_portfolio_update: float = 0  # Timestamp of last MTM update
        self.max_temp_today: float = -999.0  # Track max temp seen today
        self.last_temp_log_time: float = 0  # Timestamp of last temp log

        # Paths
        self.project_root = Path(__file__).parent.parent.parent.parent.parent
        self.predict_script = self.project_root / "kalshi_trading" / "scripts" / "predict_today.py"
        self.state_file = self.project_root / "kalshi_trading" / "kalshi-bot" / "frontend_data" / "last_prediction_state.json"

        # Frontend logger
        self.frontend_logger = FrontendLogger(
            data_dir=str(self.project_root / "kalshi_trading" / "kalshi-bot" / "frontend_data")
        )

        self.logger = logging.getLogger(f"SimpleWeatherStrategy[{location}]")

        # Load persistent state (check if we already ran today)
        self._load_prediction_state()

        # Log initial config
        self._log_config()

    def _log_config(self):
        """Log current configuration for frontend."""
        config = {
            "location": self.location,
            "prediction_hour": self.prediction_hour,
            "prediction_window_end": self.prediction_window_end,
            "nws_poll_interval_seconds": self.nws_poll_interval,
            "portfolio_update_interval_seconds": self.portfolio_update_interval,
            "min_ev": self.min_ev,
            "rel_margin": self.rel_margin,
            "kelly_frac": self.kelly_frac,
            "f_cap": self.f_cap,
            "enable_market_normalization": self.enable_market_normalization,
            "max_bet_per_market_cents": self.max_bet_per_market_cents,
            "take_profit_cents": self.take_profit_cents,
        }
        self.frontend_logger.update_config(config)

    def _load_prediction_state(self):
        """
        Load persistent prediction state from disk.
        Checks if we already ran prediction today to prevent duplicate bets on bot restart.
        """
        try:
            import json
            from datetime import timezone

            if not self.state_file.exists():
                if self.verbosity >= 2:
                    self.logger.debug("No state file found - first run")
                return

            with open(self.state_file, 'r') as f:
                state = json.load(f)

            last_prediction_date = state.get("last_prediction_date")
            if not last_prediction_date:
                return

            # Get today's date in Denver time
            denver_offset = timedelta(hours=-7)
            denver_tz = timezone(denver_offset)
            today = datetime.now(denver_tz).date().isoformat()

            # If last prediction was today, mark as already run
            if last_prediction_date == today:
                self.prediction_run_today = True
                if self.verbosity >= 1:
                    self.logger.info(
                        f"📋 Loaded state: Prediction already run today ({today}). "
                        f"Will not place duplicate bets."
                    )
            else:
                if self.verbosity >= 2:
                    self.logger.debug(
                        f"Last prediction was {last_prediction_date}, today is {today}. "
                        f"Ready to run new prediction."
                    )

        except json.JSONDecodeError as e:
            self.logger.warning(f"Failed to parse state file: {e}")
        except Exception as e:
            self.logger.warning(f"Failed to load prediction state: {e}")

    def _save_prediction_state(self):
        """
        Save persistent prediction state to disk.
        Records that we ran prediction today to prevent duplicate bets on restart.
        """
        try:
            import json
            from datetime import timezone

            # Get current Denver time
            denver_offset = timedelta(hours=-7)
            denver_tz = timezone(denver_offset)
            now = datetime.now(denver_tz)

            state = {
                "last_prediction_date": now.date().isoformat(),
                "last_prediction_time": now.isoformat(),
                "target_date": self.target_date
            }

            # Ensure directory exists
            self.state_file.parent.mkdir(parents=True, exist_ok=True)

            with open(self.state_file, 'w') as f:
                json.dump(state, f, indent=2)

            if self.verbosity >= 2:
                self.logger.debug(f"💾 Saved prediction state: {state['last_prediction_date']}")

        except Exception as e:
            self.logger.error(f"Failed to save prediction state: {e}", exc_info=True)

    async def run(self):
        """
        Main strategy loop.
        """
        self.running = True

        if self.ctx.verbosity >= 1:
            self.logger.info(
                f"🤖 Simplified Weather Bot Started. "
                f"Will run prediction at {self.prediction_hour}:00-{self.prediction_window_end}:00 window "
                f"and monitor throughout day."
            )

        # Run three concurrent tasks
        prediction_task = asyncio.create_task(self._daily_prediction_loop())
        monitoring_task = asyncio.create_task(self._monitoring_loop())
        portfolio_task = asyncio.create_task(self._portfolio_monitoring_loop())

        try:
            await asyncio.gather(prediction_task, monitoring_task, portfolio_task)
        except asyncio.CancelledError:
            self.logger.info("Strategy cancelled.")
        except Exception as e:
            self.logger.error(f"Strategy failed: {e}", exc_info=True)

    async def _daily_prediction_loop(self):
        """
        Waits until prediction hour each day, then runs prediction and places bets.
        Uses Denver time (MST/MDT) since weather is in Denver.

        Trading window enforced: only runs between prediction_hour and prediction_window_end.
        Automatically runs again next day after midnight.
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

                # Check if we're within trading window
                in_trading_window = (
                    current_hour >= self.prediction_hour and
                    current_hour < self.prediction_window_end
                )

                # Check if we should run prediction
                should_run = in_trading_window and not self.prediction_run_today

                if should_run:
                    self.logger.info(f"⏰ {current_hour}:00 MST - Running daily prediction...")
                    await self._run_prediction_and_place_bets()
                    self.prediction_run_today = True
                    self.logger.info(
                        f"✅ Prediction complete. Trading window closes at {self.prediction_window_end}:00 MST"
                    )
                elif not in_trading_window and current_hour < 23 and self.prediction_run_today:
                    # Outside window, already ran today
                    if self.ctx.verbosity >= 2:
                        self.logger.debug(
                            f"⏸️  Outside trading window ({self.prediction_hour}:00-{self.prediction_window_end}:00). "
                            f"Already ran prediction today."
                        )

                # Reset flag at midnight Denver time (prepares for next day)
                if current_hour == 0 and self.prediction_run_today:
                    self.prediction_run_today = False
                    self.logger.info("🌅 New day (Denver time) - ready for next prediction")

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

    async def _portfolio_monitoring_loop(self):
        """
        Periodically updates mark-to-market portfolio value and unrealized P&L.
        Logs portfolio summary for transparency.
        """
        while self.running:
            try:
                current_time = time.time()

                # Only update if we have positions and enough time has passed
                if (self.active_positions and
                    current_time - self.last_portfolio_update >= self.portfolio_update_interval):

                    await self._update_portfolio_mtm()
                    self.last_portfolio_update = current_time

                # Sleep for 60 seconds before checking again
                await asyncio.sleep(60)

            except Exception as e:
                self.logger.error(f"Portfolio monitoring error: {e}", exc_info=True)
                await asyncio.sleep(60)

    async def _update_portfolio_mtm(self):
        """
        Query current market prices and calculate mark-to-market portfolio value.
        Logs detailed portfolio summary.
        """
        if not self.active_positions:
            return

        try:
            # Get all tickers we hold
            tickers = list(self.active_positions.keys())

            # Query current market prices from Kalshi
            total_cost = 0
            total_current_value = 0
            total_unrealized_pnl = 0
            position_details = []

            for ticker in tickers:
                pos_data = self.active_positions[ticker]
                entry_price = pos_data["entry_price"]
                count = pos_data["count"]
                side = pos_data["side"]
                entry_time = pos_data["entry_time"]

                # Calculate cost basis
                cost = entry_price * count

                # Get current market price
                try:
                    market = await self.ctx.client.get_market(ticker=ticker)

                    # Use bid price (what we could sell for)
                    if side == "yes":
                        current_price = market.get("yes_bid", entry_price)
                    else:
                        current_price = market.get("no_bid", entry_price)

                    # If no bid available, fall back to mid price
                    if current_price is None:
                        yes_price = market.get("yes_price", 0)
                        no_price = market.get("no_price", 0)
                        current_price = yes_price if side == "yes" else no_price

                except Exception as e:
                    if self.ctx.verbosity >= 2:
                        self.logger.warning(f"Could not fetch price for {ticker}: {e}")
                    current_price = entry_price  # Fallback to entry price

                # Calculate current value and P&L
                current_value = current_price * count
                unrealized_pnl = current_value - cost

                total_cost += cost
                total_current_value += current_value
                total_unrealized_pnl += unrealized_pnl

                position_details.append({
                    "ticker": ticker,
                    "side": side,
                    "count": count,
                    "entry_price": entry_price,
                    "current_price": current_price,
                    "cost_cents": cost,
                    "value_cents": current_value,
                    "unrealized_pnl_cents": unrealized_pnl,
                    "pnl_pct": (unrealized_pnl / cost * 100) if cost > 0 else 0,
                    "hold_time_hours": (time.time() - entry_time) / 3600
                })

            # Log portfolio summary
            if self.ctx.verbosity >= 1:
                self.logger.info("=" * 60)
                self.logger.info("📊 PORTFOLIO SUMMARY (Mark-to-Market)")
                self.logger.info("=" * 60)
                self.logger.info(f"Total Positions: {len(position_details)}")
                self.logger.info(f"Total Cost:      ${total_cost / 100:.2f}")
                self.logger.info(f"Current Value:   ${total_current_value / 100:.2f}")
                self.logger.info(f"Unrealized P&L:  ${total_unrealized_pnl / 100:+.2f} ({(total_unrealized_pnl/total_cost*100) if total_cost > 0 else 0:+.1f}%)")
                self.logger.info("-" * 60)

                for pos in position_details:
                    self.logger.info(
                        f"{pos['ticker'][:25]:25s} | {pos['side']:3s} | "
                        f"{pos['count']:3d} @ {pos['entry_price']:2d}¢ → {pos['current_price']:2d}¢ | "
                        f"P&L: ${pos['unrealized_pnl_cents']/100:+.2f} ({pos['pnl_pct']:+.1f}%) | "
                        f"{pos['hold_time_hours']:.1f}h"
                    )
                self.logger.info("=" * 60)

            # Update frontend with MTM data
            positions_with_mtm = []
            for pos in position_details:
                positions_with_mtm.append({
                    "ticker": pos["ticker"],
                    "side": pos["side"],
                    "threshold": self.active_positions[pos["ticker"]]["threshold"],
                    "entry_price": pos["entry_price"],
                    "entry_time": self.active_positions[pos["ticker"]]["entry_time"],
                    "count": pos["count"],
                    "current_price": pos["current_price"],
                    "unrealized_pnl_cents": pos["unrealized_pnl_cents"]
                })

            self.frontend_logger.update_active_positions(positions_with_mtm)

        except Exception as e:
            self.logger.error(f"Failed to update portfolio MTM: {e}", exc_info=True)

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

        # Reset max temp tracker for new prediction day
        current_temp = await self._get_current_temperature()
        if current_temp is not None:
            self.max_temp_today = current_temp
            if self.ctx.verbosity >= 1:
                self.logger.info(f"🌡️  Starting temp: {current_temp:.1f}°F")

        self.logger.info(
            f"✅ Prediction: {target_date} → μ={mu:.1f}°F, σ={sigma:.1f}°F"
        )

        # Log prediction for frontend
        self.frontend_logger.log_prediction(
            target_date=target_date,
            mu=mu,
            sigma=sigma
        )

        # Step 2: Compute integer PMF from forecast
        self.integer_pmf = self._compute_integer_pmf(mu, sigma)

        if self.ctx.verbosity >= 2:
            # Log top probabilities
            top_probs = sorted(self.integer_pmf.items(), key=lambda x: x[1], reverse=True)[:5]
            self.logger.info(f"📊 Top PMF values: {[(k, f'{p:.2%}') for k, p in top_probs]}")

        # Step 3: Fetch weather markets
        markets = await self._fetch_weather_markets(target_date)
        if not markets:
            self.logger.warning(f"⚠️  No weather markets found for {target_date}")
            return

        self.logger.info(f"📊 Found {len(markets)} markets for {target_date}")

        # Step 4: Evaluate and place bets on all markets
        for market in markets:
            await self._evaluate_and_bet(market, mu, sigma)

        self.logger.info(f"✅ Betting complete. Placed {len(self.active_positions)} positions.")

        # Update active positions for frontend
        self._update_frontend_positions()

        # Save persistent state to prevent duplicate bets on restart
        self._save_prediction_state()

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

    def _compute_integer_pmf(self, mu: float, sigma: float, k_min: int = -30, k_max: int = 130) -> Dict[int, float]:
        """
        Compute integer PMF from continuous forecast.

        Assumes settlement uses integer temps with rounding to nearest integer.
        Maps integer k to true interval [k - 0.5, k + 0.5).

        P(K = k) = Φ((k + 0.5 - μ)/σ) - Φ((k - 0.5 - μ)/σ)

        Args:
            mu: Forecast mean
            sigma: Forecast standard deviation
            k_min: Minimum integer to consider (default -30°F)
            k_max: Maximum integer to consider (default 130°F)

        Returns:
            Dictionary mapping integer k to P(K=k)
        """
        pmf = {}
        total_prob = 0.0

        for k in range(k_min, k_max + 1):
            # P(k - 0.5 <= X < k + 0.5)
            p_k = stats.norm.cdf((k + 0.5 - mu) / sigma) - stats.norm.cdf((k - 0.5 - mu) / sigma)
            pmf[k] = p_k
            total_prob += p_k

        # Renormalize if truncation lost significant probability mass
        if total_prob < 0.999:
            self.logger.warning(f"PMF truncation lost {1-total_prob:.2%} probability mass, renormalizing")
            for k in pmf:
                pmf[k] /= total_prob

        return pmf

    def _parse_market_to_integers(self, ticker: str, subtitle: str = "") -> Optional[Set[int]]:
        """
        Parse a single Kalshi market ticker into the set of integer temperatures it covers.
        Drop-in replacement for existing parser; works per-market (no multi-market context).
        Conventions:
        - B<n> or B<n.m> => centered bucket around n (or n.m). e.g., B45.5 -> {45,46}, B42 -> {41,42}
        - <a>-<b> or 'a to b' => inclusive integer range {a,...,b}
        - T<n> => edge marker (heuristic):
            * if n <= 45 -> <= n  (i.e., integers <= n)
            * if n >= 50 -> >= n+1
            * else use pivot=47: <= if n <= pivot else >= n+1
            Examples: T43 -> integers <= 43, T50 -> integers >= 51
        - A<n> -> >= n (support, if present)
        - Returns None only if no numeric info is found
        """
        if not ticker:
            return None

        t = (ticker or "").upper()
        s = (subtitle or "").lower().strip()

        # 1) B<decimal or int> => centered bucket
        m = re.search(r'\bB(\d+(?:\.\d+)?)\b', t)
        if m:
            center = float(m.group(1))
            # integer k included if k in [center-0.5, center+0.5)
            lower = int(math.floor(center - 0.5 + 1e-9))
            upper = int(math.floor(center + 0.5 + 1e-9))
            lower = max(_K_MIN, lower)
            upper = min(_K_MAX, upper)
            return set(range(lower, upper + 1))

        # 2) explicit ranges in ticker like "43-44" or "43TO44"
        m = re.search(r'(\d{1,3})\s*[-–]\s*(\d{1,3})', t)
        if not m:
            m = re.search(r'(\d{1,3})\s*TO\s*(\d{1,3})', t, flags=re.IGNORECASE)
        if m:
            try:
                lower = int(m.group(1))
                upper = int(m.group(2))
                lower = max(_K_MIN, lower)
                upper = min(_K_MAX, upper)
                if lower <= upper:
                    return set(range(lower, upper + 1))
            except ValueError:
                pass

        # 3) A<number> => above or equal number
        m = re.search(r'\bA(\d+(?:\.\d+)?)\b', t)
        if m:
            val = float(m.group(1))
            start = int(math.ceil(val))
            start = max(_K_MIN, start)
            return set(range(start, _K_MAX + 1))

        # 4) T<number> edge marker (heuristic, per your rule)
        m = re.search(r'\bT(\d+(?:\.\d+)?)\b', t)
        if m:
            num = float(m.group(1))
            n_int = int(math.floor(num))
            # Heuristic thresholds — matches your examples:
            # T43 -> <= 43 ; T50 -> >= 51
            if n_int <= 45:
                # treat as <= n_int
                upper = min(_K_MAX, n_int)
                return set(range(_K_MIN, upper + 1))
            elif n_int >= 50:
                # treat as >= n_int + 1 (per your rule T50 -> >= 51)
                start = min(_K_MAX, n_int + 1)
                return set(range(start, _K_MAX + 1))
            else:
                # in-between (46..49) use pivot heuristic
                pivot = 47
                if n_int <= pivot:
                    upper = min(_K_MAX, n_int)
                    return set(range(_K_MIN, upper + 1))
                else:
                    start = min(_K_MAX, n_int + 1)
                    return set(range(start, _K_MAX + 1))

        # 5) fallback: try to find any numeric in ticker and interpret as centered bucket
        m = re.search(r'(\d+(?:\.\d+)?)', t)
        if m:
            num = float(m.group(1))
            # treat as centered bucket by default (this covers odd cases)
            lower = int(math.floor(num - 0.5 + 1e-9))
            upper = int(math.floor(num + 0.5 + 1e-9))
            lower = max(_K_MIN, lower)
            upper = min(_K_MAX, upper)
            return set(range(lower, upper + 1))

        # optional: try subtitle fallback if provided (not required per your note)
        if s:
            # "below X"
            m = re.search(r'below\s+(\d{1,3})', s)
            if m:
                thresh = int(m.group(1))
                return set(range(_K_MIN, min(_K_MAX, thresh) + 1))
            # "X or above"
            m = re.search(r'(\d{1,3})\s*(or above|\+|and above)', s)
            if m:
                thresh = int(m.group(1))
                return set(range(max(_K_MIN, thresh), _K_MAX + 1))
            # "X to Y"
            m = re.search(r'(\d{1,3})\s*(?:to|-|–)\s*(\d{1,3})', s)
            if m:
                low = int(m.group(1)); high = int(m.group(2))
                low = max(_K_MIN, low); high = min(_K_MAX, high)
                return set(range(low, high + 1))

        # nothing found
        if hasattr(self, "logger"):
            self.logger.warning(f"Could not parse market integers from ticker={ticker}, subtitle={subtitle}")
        return None

    def _compute_market_model_prob(self, market_integers: Set[int]) -> float:
        """
        Compute model probability for a market given its integer set.

        Args:
            market_integers: Set of integer temps covered by market

        Returns:
            P(K in market_integers) according to model PMF
        """
        return sum(self.integer_pmf.get(k, 0.0) for k in market_integers)

    def _compute_market_implied_prob(self, market: dict) -> Optional[float]:
        """
        Compute market-implied single-market probability estimate from quoted prices.

        Real Kalshi markets have bid/ask spreads and don't form clean probability distribution.
        We compute p_mid as midpoint estimate (does NOT assume normalization).

        If both yes_ask and no_ask available:
            p_mid = 0.5 * (yes_ask + (1 - no_ask))
        If only yes_ask:
            p_mid = yes_ask
        If only no_ask:
            p_mid = 1 - no_ask

        Args:
            market: Market dict from Kalshi API

        Returns:
            p_mid in [0, 1] or None if no prices available
        """
        yes_ask = market.get("yes_ask")
        no_ask = market.get("no_ask")

        # Fallback to yes_price/no_price if ask not available
        if yes_ask is None:
            yes_ask = market.get("yes_price")
        if no_ask is None:
            no_ask = market.get("no_price")

        # Convert from cents to probability [0, 1]
        yes_ask_prob = yes_ask / 100.0 if yes_ask is not None else None
        no_ask_prob = no_ask / 100.0 if no_ask is not None else None

        # Compute p_mid
        if yes_ask_prob is not None and no_ask_prob is not None:
            # Both sides available: midpoint
            p_mid = 0.5 * (yes_ask_prob + (1 - no_ask_prob))
        elif yes_ask_prob is not None:
            # Only yes side
            p_mid = yes_ask_prob
        elif no_ask_prob is not None:
            # Only no side
            p_mid = 1 - no_ask_prob
        else:
            # No prices available
            return None

        return p_mid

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
        Evaluate market and place bet if EV and relative margin conditions met.

        Decision flow:
        1. Parse market → integer set
        2. Compute p_model from integer PMF
        3. Compute p_mid from market prices
        4. Optionally normalize p_mid across all markets (if enabled)
        5. Calculate EV using raw ask prices
        6. Check: EV >= min_ev AND p_model >= p_ref + rel_margin
        7. If conditions met, size using fractional Kelly with cap
        8. Place trade

        Args:
            market: Market dict from Kalshi API
            mu: Forecast mean (for logging)
            sigma: Forecast std (for logging)
        """
        ticker = market.get("ticker", "")
        subtitle = market.get("subtitle", "")

        # Step 1: Parse market to integer set
        market_integers = self._parse_market_to_integers(ticker, subtitle)
        if market_integers is None:
            if self.ctx.verbosity >= 2:
                self.logger.warning(f"Skipping {ticker} - could not parse market integers")
            return

        # Step 2: Compute model probability for this market
        p_model = self._compute_market_model_prob(market_integers)

        # Step 3: Compute market-implied probability
        p_mid = self._compute_market_implied_prob(market)
        if p_mid is None:
            if self.ctx.verbosity >= 2:
                self.logger.warning(f"Skipping {ticker} - no price data")
            return

        # Step 4: Determine reference probability for relative margin check
        # NOTE: Normalization (if enabled) is only used for rel_margin comparison,
        # NOT for EV calculation or sizing (those always use raw prices)
        p_ref = p_mid  # Default: no normalization

        if self.enable_market_normalization:
            # TODO: To properly normalize, we'd need to process all markets together
            # For now, single-market evaluation uses p_mid as p_ref
            # A full implementation would batch-process all markets and normalize p_mid values
            self.logger.debug(f"Normalization enabled but not implemented for single-market eval")

        # Step 5: Get tradable prices
        yes_ask = market.get("yes_ask")
        no_ask = market.get("no_ask")

        # Fallback to yes_price/no_price if ask not available
        if yes_ask is None:
            yes_ask = market.get("yes_price")
        if no_ask is None:
            no_ask = market.get("no_price")

        if yes_ask is None or no_ask is None:
            if self.ctx.verbosity >= 2:
                self.logger.warning(f"Skipping {ticker} - missing ask prices")
            return

        # Convert to [0, 1]
        yes_ask_prob = yes_ask / 100.0
        no_ask_prob = no_ask / 100.0

        # Step 6: Calculate EV for both sides (using RAW ask prices)
        # EV for buying YES at yes_ask:
        # EV_yes = p_model * (1 - yes_ask) - (1 - p_model) * yes_ask
        #        = p_model - yes_ask
        ev_yes = p_model - yes_ask_prob

        # EV for buying NO at no_ask:
        # EV_no = (1 - p_model) * (1 - no_ask) - p_model * no_ask
        #       = (1 - p_model) - no_ask
        ev_no = (1 - p_model) - no_ask_prob

        # Step 7: Decision logic
        # For YES: (A) ev_yes >= min_ev AND (B) p_model >= p_ref + rel_margin
        # For NO:  (A) ev_no >= min_ev AND (B) (1 - p_model) >= (1 - p_ref) + rel_margin
        #          Which simplifies to: p_model <= p_ref - rel_margin

        can_buy_yes = (ev_yes >= self.min_ev) and (p_model >= p_ref + self.rel_margin)
        can_buy_no = (ev_no >= self.min_ev) and (p_model <= p_ref - self.rel_margin)

        # Determine best side
        best_side = None
        best_ev = 0
        best_price_cents = 0
        best_price_prob = 0

        if can_buy_yes and ev_yes > ev_no:
            best_side = "yes"
            best_ev = ev_yes
            best_price_cents = yes_ask
            best_price_prob = yes_ask_prob
        elif can_buy_no and ev_no > ev_yes:
            best_side = "no"
            best_ev = ev_no
            best_price_cents = no_ask
            best_price_prob = no_ask_prob
        elif can_buy_yes:
            best_side = "yes"
            best_ev = ev_yes
            best_price_cents = yes_ask
            best_price_prob = yes_ask_prob
        elif can_buy_no:
            best_side = "no"
            best_ev = ev_no
            best_price_cents = no_ask
            best_price_prob = no_ask_prob

        # If no side passes criteria, log and skip
        if best_side is None:
            # Determine skip reason
            max_ev = max(ev_yes, ev_no)
            if max_ev < self.min_ev:
                decision = "NO_EV"
            else:
                decision = "NO_MARGIN"

            self.frontend_logger.log_signal(
                ticker=ticker,
                side="n/a",
                threshold=0,  # Not applicable for integer set markets
                model_prob=p_model,
                market_prob=p_mid,
                edge=max_ev,
                kelly_fraction=0,
                bet_size_cents=0,
                count=0,
                decision=decision
            )

            if self.ctx.verbosity >= 2:
                self.logger.debug(
                    f"SKIP {ticker}: p_model={p_model:.2%}, p_mid={p_mid:.2%}, "
                    f"ev_yes={ev_yes:.3f}, ev_no={ev_no:.3f}, decision={decision}"
                )
            return

        # Step 8: Kelly sizing
        # Get available capital (bankroll)
        available_capital_cents = self.ctx.trader.risk_manager.available_capital_cents()

        # Full Kelly formula for binary outcome:
        # For buying YES at price p: f* = (p_model - price) / (1 - price)
        # For buying NO at price p: f* = ((1-p_model) - price) / (1 - price)

        if best_side == "yes":
            if best_price_prob >= 1.0:
                kelly_full = 0.0
            else:
                kelly_full = (p_model - best_price_prob) / (1.0 - best_price_prob)
        else:  # "no"
            if best_price_prob >= 1.0:
                kelly_full = 0.0
            else:
                kelly_full = ((1 - p_model) - best_price_prob) / (1.0 - best_price_prob)

        # Apply Kelly fraction and cap
        kelly_fraction = self.kelly_frac * kelly_full
        kelly_fraction = max(0, min(kelly_fraction, self.f_cap))

        # Calculate bet size
        bet_size_cents = int(available_capital_cents * kelly_fraction)

        # Apply hard cap per market
        bet_size_cents = min(bet_size_cents, self.max_bet_per_market_cents)

        if bet_size_cents <= 0:
            self.frontend_logger.log_signal(
                ticker=ticker,
                side=best_side,
                threshold=0,
                model_prob=p_model,
                market_prob=p_mid,
                edge=best_ev,
                kelly_fraction=kelly_fraction,
                bet_size_cents=0,
                count=0,
                decision="KELLY_ZERO"
            )

            if self.ctx.verbosity >= 2:
                self.logger.debug(f"SKIP {ticker} - Kelly size is 0")
            return

        # Calculate contract count (whole shares only)
        count = calculate_contract_count(bet_size_cents, best_price_cents)

        if count == 0:
            if self.ctx.verbosity >= 2:
                self.logger.debug(f"SKIP {ticker} - Not enough for 1 share")
            return

        # Step 9: Log signal
        self.frontend_logger.log_signal(
            ticker=ticker,
            side=best_side,
            threshold=0,  # Not used for integer set markets
            model_prob=p_model,
            market_prob=p_mid,
            edge=best_ev,
            kelly_fraction=kelly_fraction,
            bet_size_cents=bet_size_cents,
            count=count,
            decision="BUY"
        )

        if self.ctx.verbosity >= 1:
            self.logger.info(
                f"📊 BUY {best_side.upper()}: {ticker} @ {best_price_cents}¢ "
                f"(EV={best_ev:+.3f}, p_model={p_model:.2%}, Kelly={kelly_fraction:.2%}, {count} shares)"
            )

        # Step 10: Track position
        # For integer set markets, store representative threshold for monitoring
        if market_integers:
            representative_threshold = max(market_integers) if best_side == "yes" else min(market_integers)
        else:
            representative_threshold = 0

        self.active_positions[ticker] = {
            "threshold": representative_threshold,
            "side": best_side,
            "entry_price": best_price_cents,
            "count": count,
            "entry_time": time.time()
        }

        # Step 11: Place order (respects dry_run mode in signal())
        # Auto take-profit at entry + take_profit_cents (configurable)
        sell_price = min(99, best_price_cents + self.take_profit_cents)
        await self.signal(
            ticker,
            side=best_side,
            buy=best_price_cents,
            sell=sell_price,
            count=count
        )

    async def _check_temperature_thresholds(self):
        """
        Poll NWS and exit positions when outcomes become certain.

        Correct logic:
        - YES positions: Exit if temp EXCEEDS the range upward (YES is impossible)
        - NO positions: Don't auto-exit (uncertain until EOD unless temp far outside range)

        Market settles on MAX temp for the day, so:
        - If temp hits 46°F and we have YES on {44,45}: YES is impossible, dump at 1¢
        - If temp hits 46°F and we have NO on {44,45}: NO won, but hold (will settle at 99¢)
        - If temp is 45°F (in range): Uncertain - temp might stay or rise further
        """
        if not self.active_positions:
            # Still update max temp even without positions
            current_temp = await self._get_current_temperature()
            if current_temp is not None:
                self._update_max_temp(current_temp)
            return

        # Get current temp
        current_temp = await self._get_current_temperature()
        if current_temp is None:
            return

        # Update max temp tracker
        self._update_max_temp(current_temp)

        # Log observation for frontend
        self.frontend_logger.log_observation(current_temp)

        # Round current temp to integer for evaluation
        current_temp_int = int(round(current_temp))

        # Log current and max temp every 10 minutes
        current_time = time.time()
        if current_time - self.last_temp_log_time >= 600:  # 10 minutes
            if self.ctx.verbosity >= 1:
                self.logger.info(
                    f"🌡️  Current temp: {current_temp:.1f}°F | "
                    f"Max temp seen today: {self.max_temp_today:.1f}°F"
                )
            self.last_temp_log_time = current_time
        elif self.ctx.verbosity >= 2:
            self.logger.info(
                f"🌡️  Current: {current_temp:.1f}°F | Max today: {self.max_temp_today:.1f}°F"
            )

        # Evaluate each position using integer set logic
        positions_to_exit = []
        impossible_markets = []

        for ticker, pos_data in self.active_positions.items():
            side = pos_data["side"]

            # Parse market to integer set
            market_integers = self._parse_market_to_integers(ticker, "")

            if market_integers is None:
                # Can't parse, skip auto-exit for this market
                continue

            # Determine if position is certain to lose
            is_certain_loss = False
            reason = ""

            if side == "yes":
                # YES wins if final temp in market_integers
                # YES is CERTAIN to lose if current temp exceeds the range upward
                # (temps don't drop significantly during the day)
                max_temp_in_range = max(market_integers) if market_integers else -999
                if current_temp_int > max_temp_in_range:
                    is_certain_loss = True
                    reason = f"Temp {current_temp_int}°F exceeded range (max in range: {max_temp_in_range}°F) - YES impossible"

            else:  # side == "no"
                # NO wins if final temp NOT in market_integers
                # Don't auto-exit NO positions based on temp being in range
                # (temp might rise further and NO could still win)
                #
                # We could add logic here to exit if we're CERTAIN NO lost
                # (e.g., late in day + temp in range + high confidence temp won't rise)
                # but for now, let NO positions ride
                pass

            if is_certain_loss:
                positions_to_exit.append((ticker, current_temp, reason, pos_data))
                impossible_markets.append({
                    "ticker": ticker,
                    "side": side,
                    "reason": reason
                })

        # Log advisory message if any markets are impossible
        if impossible_markets and self.ctx.verbosity >= 1:
            self.logger.info("⚠️  IMPOSSIBLE MARKETS DETECTED:")
            for mkt in impossible_markets:
                self.logger.info(
                    f"   {mkt['ticker']} {mkt['side'].upper()}: {mkt['reason']}"
                )

        # Exit positions
        for ticker, current_temp, reason, pos_data in positions_to_exit:
            if self.ctx.verbosity >= 1:
                self.logger.info(
                    f"🚨 AUTO-EXIT: {ticker} - {reason} - DUMPING AT 1¢"
                )

            await self._exit_position(ticker, pos_data, "CERTAIN_LOSS")

        # Update frontend positions
        if positions_to_exit:
            self._update_frontend_positions()

    def _update_max_temp(self, current_temp: float):
        """Update max temp seen today and reset at midnight."""
        from datetime import timezone

        # Check if we need to reset max temp (new day)
        denver_offset = timedelta(hours=-7)
        denver_tz = timezone(denver_offset)
        current_date = datetime.now(denver_tz).date()

        # Reset max temp at midnight (if target_date changed)
        if self.target_date:
            try:
                target_date_obj = datetime.strptime(self.target_date, "%Y-%m-%d").date()
                if current_date != target_date_obj:
                    # New day, reset max temp
                    self.max_temp_today = current_temp
                    if self.ctx.verbosity >= 1:
                        self.logger.info(f"🌅 New day detected - resetting max temp to {current_temp:.1f}°F")
                    return
            except ValueError:
                pass

        # Update max temp
        if current_temp > self.max_temp_today:
            old_max = self.max_temp_today
            self.max_temp_today = current_temp
            if self.ctx.verbosity >= 1 and old_max > -999:
                self.logger.info(f"🔥 New max temp: {current_temp:.1f}°F (previous: {old_max:.1f}°F)")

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
