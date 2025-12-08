"""
Service for executing the trading bot on-demand.

This service:
1. Runs the prediction script to get temperature forecast
2. Fetches weather markets from Kalshi
3. Evaluates markets and places bets based on strategy parameters
4. Returns detailed execution results
"""
import os
import sys
import subprocess
import time
import math
import re
from pathlib import Path
from typing import Dict, Set, Optional, Tuple, List
from datetime import datetime
from scipy import stats
from io import StringIO
from contextlib import redirect_stdout

from models import BotExecutionRequest, BotExecutionResponse, BotExecutionBet


class BotExecutionService:
    """Service for running the trading bot on-demand."""

    # Temperature bounds for PMF
    _K_MIN = -30
    _K_MAX = 130

    def __init__(self):
        """Initialize the bot execution service."""
        # Get project root (go up from dashboard_backend to kalshi-bot to kalshi_trading to root)
        self.dashboard_dir = Path(__file__).parent.parent
        self.kalshi_bot_dir = self.dashboard_dir.parent
        self.kalshi_trading_dir = self.kalshi_bot_dir.parent
        self.project_root = self.kalshi_trading_dir.parent

        # Path to prediction script
        self.predict_script = self.project_root / "kalshi_trading" / "scripts" / "predict_today.py"

    async def execute_bot(
        self,
        request: BotExecutionRequest,
        kalshi_client,
        user_id: str
    ) -> BotExecutionResponse:
        """
        Execute the trading bot with the given parameters.

        Args:
            request: Bot execution parameters
            kalshi_client: Kalshi API client
            user_id: User ID for logging

        Returns:
            BotExecutionResponse with execution details
        """
        start_time = time.time()

        # Capture all print statements
        log_buffer = StringIO()
        logs = []

        try:
            # Redirect stdout to capture logs
            with redirect_stdout(log_buffer):
                # Step 1: Run prediction
                prediction_result = await self._run_prediction()
                if prediction_result is None:
                    logs = log_buffer.getvalue().split('\n')
                    return BotExecutionResponse(
                        success=False,
                        message="Failed to generate prediction",
                        simulation_mode=request.simulation_mode,
                        target_date="",
                        mu=0.0,
                        sigma=0.0,
                        range_95_low=0.0,
                        range_95_high=0.0,
                        markets_found=0,
                        markets_evaluated=0,
                        bets_attempted=0,
                        bets_successful=0,
                        bets_failed=0,
                        total_capital_deployed_cents=0,
                        bets=[],
                        logs=logs,
                        execution_time_seconds=time.time() - start_time,
                        timestamp=datetime.utcnow().isoformat(),
                        error="Prediction script failed or returned invalid output"
                    )

                mu, sigma, target_date = prediction_result

                print(f"\n{'='*80}")
                print(f"BOT EXECUTION SUMMARY")
                print(f"{'='*80}")
                print(f"🎮 Execution Mode: {'🔵 SIMULATION' if request.simulation_mode else '🔴 LIVE TRADING'}")
                if request.simulation_mode:
                    print(f"   ⚠️  Orders will NOT be placed on Kalshi (dry run)")
                else:
                    print(f"   ⚠️  Orders WILL be placed on Kalshi with REAL money!")
                print(f"\n📅 Target Date: {target_date}")
                print(f"🌡️  Prediction: μ = {mu:.1f}°F, σ = {sigma:.1f}°F")
                print(f"📊 95% Range: {mu-2*sigma:.1f}°F - {mu+2*sigma:.1f}°F")
                print(f"\n⚙️  Strategy Parameters:")
                print(f"   Max Exposure: ${request.max_exposure_cents/100:.2f}")
                print(f"   Min EV: {request.min_ev:.4f} ({request.min_ev*100:.2f}¢)")
                print(f"   Relative Margin: {request.rel_margin:.4f} ({request.rel_margin*100:.2f}%)")
                print(f"   Kelly Fraction: {request.kelly_frac}")
                print(f"   Kelly Cap: {request.f_cap} ({request.f_cap*100:.1f}%)")
                print(f"   Max Bet Per Market: ${request.max_bet_per_market_cents/100:.2f}")
                print(f"{'='*80}\n")

                # Step 2: Compute integer PMF
                integer_pmf = self._compute_integer_pmf(mu, sigma)

                # Log top probabilities
                top_probs = sorted(integer_pmf.items(), key=lambda x: x[1], reverse=True)[:10]
                print(f"🎲 Top 10 Temperature Probabilities:")
                for temp, prob in top_probs:
                    print(f"   {temp}°F: {prob:.2%}")
                print()

                # Step 3: Fetch markets for target date
                markets = await self._fetch_weather_markets(kalshi_client, target_date)

                print(f"🔍 Found {len(markets)} open markets for {target_date}")
                if markets:
                    print(f"   Markets: {', '.join([m.get('ticker', '') for m in markets[:5]])}")
                    if len(markets) > 5:
                        print(f"   ... and {len(markets) - 5} more")
                print()

                # Step 4: Evaluate and place bets
                bets = []
                bets_successful = 0
                bets_failed = 0
                total_capital_deployed = 0

                for market in markets:
                    bet_result = await self._evaluate_and_bet(
                        market=market,
                        integer_pmf=integer_pmf,
                        request=request,
                        kalshi_client=kalshi_client
                    )

                    if bet_result:
                        bets.append(bet_result)
                        if bet_result.success:
                            bets_successful += 1
                            total_capital_deployed += bet_result.total_cost_cents
                        else:
                            bets_failed += 1

                # Step 5: Build response
                execution_time = time.time() - start_time

                print(f"\n{'='*80}")
                print(f"EXECUTION COMPLETE")
                print(f"{'='*80}")
                print(f"⏱️  Execution Time: {execution_time:.2f}s")
                print(f"📊 Markets: {len(markets)} found, {len(bets)} evaluated")
                print(f"✅ Bets Successful: {bets_successful}")
                print(f"❌ Bets Failed: {bets_failed}")
                print(f"💰 Capital Deployed: ${total_capital_deployed/100:.2f}")
                print(f"{'='*80}\n")

            # Capture logs after execution
            logs = log_buffer.getvalue().split('\n')

            return BotExecutionResponse(
                success=True,
                message=f"Bot executed successfully. {'Simulated' if request.simulation_mode else 'Placed'} {bets_successful} bets.",
                simulation_mode=request.simulation_mode,
                target_date=target_date,
                mu=mu,
                sigma=sigma,
                range_95_low=mu - 2 * sigma,
                range_95_high=mu + 2 * sigma,
                markets_found=len(markets),
                markets_evaluated=len(bets),
                bets_attempted=len(bets),
                bets_successful=bets_successful,
                bets_failed=bets_failed,
                total_capital_deployed_cents=total_capital_deployed,
                bets=bets,
                logs=logs,
                execution_time_seconds=execution_time,
                timestamp=datetime.utcnow().isoformat()
            )

        except Exception as e:
            execution_time = time.time() - start_time
            # Capture any logs that were generated before the error
            logs = log_buffer.getvalue().split('\n')
            return BotExecutionResponse(
                success=False,
                message=f"Bot execution failed: {str(e)}",
                simulation_mode=request.simulation_mode,
                target_date="",
                mu=0.0,
                sigma=0.0,
                range_95_low=0.0,
                range_95_high=0.0,
                markets_found=0,
                markets_evaluated=0,
                bets_attempted=0,
                bets_successful=0,
                bets_failed=0,
                total_capital_deployed_cents=0,
                bets=[],
                logs=logs,
                execution_time_seconds=execution_time,
                timestamp=datetime.utcnow().isoformat(),
                error=str(e)
            )

    async def _run_prediction(self) -> Optional[Tuple[float, float, str]]:
        """
        Run predict_today.py and parse output.

        Returns:
            Tuple of (mu, sigma, target_date) or None on failure
        """
        try:
            # Set threading env vars before running script
            env = os.environ.copy()
            env['OMP_NUM_THREADS'] = '1'
            env['MKL_NUM_THREADS'] = '1'
            env['OPENBLAS_NUM_THREADS'] = '1'
            env['VECLIB_MAXIMUM_THREADS'] = '1'
            env['NUMEXPR_NUM_THREADS'] = '1'

            result = subprocess.run(
                [sys.executable, str(self.predict_script)],
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                timeout=120,
                env=env
            )

            # Parse output regardless of return code (script may print results before failing)
            output = result.stdout
            stderr = result.stderr

            if result.returncode != 0:
                print(f"Prediction script failed with return code {result.returncode}")
                if stderr:
                    print(f"STDERR: {stderr}")
                # Continue trying to parse output anyway

            # Check if output contains error indicators
            if "KeyError" in stderr or "Traceback" in stderr:
                print(f"Prediction script encountered an error in STDERR:")
                print(stderr)
                # Try to extract useful info from stdout anyway

            lines = output.strip().split('\n')

            target_date = None
            mu = None
            sigma = None

            # Also look for individual model predictions as fallback
            enhanced_xgb_pred = None

            for line in lines:
                # Extract date from "Prediction for 2025-12-06:" or "Predicting high temperature for: 2025-12-06"
                if "Prediction for" in line or "Predicting high temperature for:" in line:
                    try:
                        # Try both formats
                        if "Prediction for" in line:
                            parts = line.split("Prediction for")
                        else:
                            parts = line.split("Predicting high temperature for:")

                        if len(parts) > 1:
                            target_date = parts[1].strip().rstrip(':').strip()
                    except Exception:
                        pass

                # Extract mu from "Ensemble μ = 46.6°F"
                if "Ensemble μ" in line or "Ensemble mu" in line:
                    try:
                        if "=" in line:
                            value_part = line.split("=")[1].strip()
                            mu_str = value_part.replace("°F", "").strip()
                            mu = float(mu_str)
                    except (IndexError, ValueError):
                        pass

                # Extract sigma from "Ensemble σ = 2.3°F"
                if ("Ensemble σ" in line or "Ensemble sigma" in line) and "=" in line:
                    try:
                        value_part = line.split("=")[1].strip()
                        sigma_str = value_part.replace("°F", "").strip()
                        sigma = float(sigma_str)
                    except (IndexError, ValueError):
                        pass

                # Fallback: Extract XGBoost prediction
                if "Enhanced XGBoost:" in line:
                    try:
                        value_part = line.split("Enhanced XGBoost:")[1].strip()
                        xgb_str = value_part.replace("°F", "").strip()
                        enhanced_xgb_pred = float(xgb_str)
                    except (IndexError, ValueError):
                        pass

            # If we got target_date but no ensemble prediction, use single model with estimated sigma
            if target_date and enhanced_xgb_pred and (mu is None or sigma is None):
                print(f"⚠️  Ensemble prediction failed, using single XGBoost model as fallback")
                mu = enhanced_xgb_pred
                sigma = 1.0  # Reasonable default sigma for temperature predictions
                print(f"Using XGBoost prediction: μ={mu:.1f}°F, estimated σ={sigma:.1f}°F")

            if mu is None or sigma is None or target_date is None:
                print(f"Could not parse prediction output (mu={mu}, sigma={sigma}, date={target_date})")
                if result.returncode != 0:
                    print(f"Full output:\n{output}")
                    print(f"Full stderr:\n{stderr}")
                return None

            return (mu, sigma, target_date)

        except subprocess.TimeoutExpired:
            print("Prediction script timed out")
            return None
        except Exception as e:
            print(f"Failed to run prediction: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _compute_integer_pmf(self, mu: float, sigma: float) -> Dict[int, float]:
        """
        Compute integer PMF from continuous forecast.

        Args:
            mu: Forecast mean
            sigma: Forecast standard deviation

        Returns:
            Dictionary mapping integer k to P(K=k)
        """
        pmf = {}
        total_prob = 0.0

        for k in range(self._K_MIN, self._K_MAX + 1):
            # P(k - 0.5 <= X < k + 0.5)
            p_k = stats.norm.cdf((k + 0.5 - mu) / sigma) - stats.norm.cdf((k - 0.5 - mu) / sigma)
            pmf[k] = p_k
            total_prob += p_k

        # Renormalize if truncation lost significant probability mass
        if total_prob < 0.999:
            for k in pmf:
                pmf[k] /= total_prob

        return pmf

    async def _fetch_weather_markets(self, kalshi_client, target_date: str) -> List[Dict]:
        """
        Fetch all weather markets for target date.

        Args:
            kalshi_client: Kalshi API client
            target_date: Date string in YYYY-MM-DD format

        Returns:
            List of market dictionaries
        """
        markets = []
        cursor = None

        try:
            # Use correct Kalshi series ticker
            series_ticker = "KXHIGHDEN"  # Denver high temperature series

            # Convert target_date to Kalshi format
            # "2025-12-06" -> "25DEC06"
            date_obj = datetime.strptime(target_date, "%Y-%m-%d")
            kalshi_date = date_obj.strftime("%y%b%d").upper()  # "25DEC06"

            print(f"Fetching markets for series={series_ticker}, date={kalshi_date}")

            while True:
                response = await kalshi_client.get_markets(
                    series_ticker=series_ticker,
                    status="open",  # Only open markets
                    limit=1000,
                    cursor=cursor
                )

                for market in response.get("markets", []):
                    ticker = market.get("ticker", "")

                    # Check if market is for target date
                    if kalshi_date in ticker:
                        markets.append(market)

                cursor = response.get("cursor")
                if not cursor:
                    break

            return markets

        except Exception as e:
            print(f"Failed to fetch markets: {e}")
            return []

    def _parse_market_to_integers(self, ticker: str, subtitle: str = "") -> Optional[Set[int]]:
        """
        Parse a Kalshi market ticker into the set of integer temperatures it covers.

        Args:
            ticker: Market ticker (e.g., "KXHIGHDEN-25DEC06-B47.5")
            subtitle: Market subtitle (optional)

        Returns:
            Set of integer temperatures or None if parsing fails
        """
        if not ticker:
            return None

        t = (ticker or "").upper()
        s = (subtitle or "").lower().strip()

        # 1) B<decimal or int> => centered bucket
        m = re.search(r'\bB(\d+(?:\.\d+)?)\b', t)
        if m:
            center = float(m.group(1))
            lower = int(math.floor(center - 0.5 + 1e-9))
            upper = int(math.floor(center + 0.5 + 1e-9))
            lower = max(self._K_MIN, lower)
            upper = min(self._K_MAX, upper)
            return set(range(lower, upper + 1))

        # 2) explicit ranges in ticker like "43-44" or "43TO44"
        m = re.search(r'(\d{1,3})\s*[-–]\s*(\d{1,3})', t)
        if not m:
            m = re.search(r'(\d{1,3})\s*TO\s*(\d{1,3})', t, flags=re.IGNORECASE)
        if m:
            try:
                lower = int(m.group(1))
                upper = int(m.group(2))
                lower = max(self._K_MIN, lower)
                upper = min(self._K_MAX, upper)
                if lower <= upper:
                    return set(range(lower, upper + 1))
            except ValueError:
                pass

        # 3) A<number> => above or equal number
        m = re.search(r'\bA(\d+(?:\.\d+)?)\b', t)
        if m:
            val = float(m.group(1))
            start = int(math.ceil(val))
            start = max(self._K_MIN, start)
            return set(range(start, self._K_MAX + 1))

        # 4) T<number> edge marker
        m = re.search(r'\bT(\d+(?:\.\d+)?)\b', t)
        if m:
            num = float(m.group(1))
            n_int = int(math.floor(num))
            if n_int <= 45:
                upper = min(self._K_MAX, n_int)
                return set(range(self._K_MIN, upper + 1))
            elif n_int >= 50:
                start = min(self._K_MAX, n_int + 1)
                return set(range(start, self._K_MAX + 1))
            else:
                pivot = 47
                if n_int <= pivot:
                    upper = min(self._K_MAX, n_int)
                    return set(range(self._K_MIN, upper + 1))
                else:
                    start = min(self._K_MAX, n_int + 1)
                    return set(range(start, self._K_MAX + 1))

        # 5) fallback: try to find any numeric
        m = re.search(r'(\d+(?:\.\d+)?)', t)
        if m:
            num = float(m.group(1))
            lower = int(math.floor(num - 0.5 + 1e-9))
            upper = int(math.floor(num + 0.5 + 1e-9))
            lower = max(self._K_MIN, lower)
            upper = min(self._K_MAX, upper)
            return set(range(lower, upper + 1))

        return None

    def _compute_market_model_prob(self, market_integers: Set[int], integer_pmf: Dict[int, float]) -> float:
        """
        Compute model probability for a market.

        Args:
            market_integers: Set of integer temps covered by market
            integer_pmf: Integer PMF from forecast

        Returns:
            P(K in market_integers)
        """
        return sum(integer_pmf.get(k, 0.0) for k in market_integers)

    def _compute_market_implied_prob(self, market: dict) -> Optional[float]:
        """
        Compute market-implied probability from quoted prices.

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
            p_mid = 0.5 * (yes_ask_prob + (1 - no_ask_prob))
        elif yes_ask_prob is not None:
            p_mid = yes_ask_prob
        elif no_ask_prob is not None:
            p_mid = 1 - no_ask_prob
        else:
            return None

        return p_mid

    async def _evaluate_and_bet(
        self,
        market: dict,
        integer_pmf: Dict[int, float],
        request: BotExecutionRequest,
        kalshi_client
    ) -> Optional[BotExecutionBet]:
        """
        Evaluate a market and place bet if conditions are met.

        Args:
            market: Market dict from Kalshi API
            integer_pmf: Integer PMF from forecast
            request: Bot execution parameters
            kalshi_client: Kalshi API client

        Returns:
            BotExecutionBet or None if market is skipped
        """
        ticker = market.get("ticker", "")
        subtitle = market.get("subtitle", "")

        print(f"\n{'='*80}")
        print(f"Evaluating market: {ticker}")
        print(f"{'='*80}")

        # Step 1: Parse market to integer set
        market_integers = self._parse_market_to_integers(ticker, subtitle)
        if market_integers is None:
            print(f"❌ SKIP: Could not parse market integers from ticker")
            return None

        print(f"📊 Temperature range: {sorted(market_integers)}")

        # Step 2: Compute model probability
        p_model = self._compute_market_model_prob(market_integers, integer_pmf)
        print(f"🤖 Model probability: {p_model:.1%}")

        # Step 3: Compute market-implied probability
        p_mid = self._compute_market_implied_prob(market)
        if p_mid is None:
            print(f"❌ SKIP: No price data available")
            return None

        print(f"💰 Market probability (mid): {p_mid:.1%}")

        # Step 4: Get tradable prices
        yes_ask = market.get("yes_ask") or market.get("yes_price")
        no_ask = market.get("no_ask") or market.get("no_price")

        print(f"💵 Prices: YES ask={yes_ask}¢, NO ask={no_ask}¢")

        if yes_ask is None and no_ask is None:
            print(f"❌ SKIP: No tradable prices available")
            return None

        # Step 5: Calculate EV for both sides
        yes_ask_prob = yes_ask / 100.0 if yes_ask is not None else None
        no_ask_prob = no_ask / 100.0 if no_ask is not None else None

        ev_yes = p_model - yes_ask_prob if yes_ask_prob is not None else -999
        ev_no = (1 - p_model) - no_ask_prob if no_ask_prob is not None else -999

        print(f"\n📈 EV Analysis:")
        if yes_ask_prob is not None:
            print(f"   YES: EV = {ev_yes:.4f} ({ev_yes*100:.2f}¢)")
            print(f"        Condition: EV >= {request.min_ev:.4f} AND p_model >= p_mid + {request.rel_margin:.4f}")
            print(f"        Check: {ev_yes:.4f} >= {request.min_ev:.4f} = {ev_yes >= request.min_ev}")
            print(f"        Check: {p_model:.4f} >= {p_mid + request.rel_margin:.4f} = {p_model >= p_mid + request.rel_margin}")

        if no_ask_prob is not None:
            print(f"   NO:  EV = {ev_no:.4f} ({ev_no*100:.2f}¢)")
            print(f"        Condition: EV >= {request.min_ev:.4f} AND (1-p_model) >= (1-p_mid) + {request.rel_margin:.4f}")
            print(f"        Check: {ev_no:.4f} >= {request.min_ev:.4f} = {ev_no >= request.min_ev}")
            print(f"        Check: {1-p_model:.4f} >= {1-p_mid + request.rel_margin:.4f} = {(1-p_model) >= (1-p_mid) + request.rel_margin}")

        # Step 6: Determine best side
        side = None
        ev = None
        ask_price = None

        # Check YES side
        if ev_yes >= request.min_ev and p_model >= p_mid + request.rel_margin:
            side = "yes"
            ev = ev_yes
            ask_price = yes_ask
            print(f"\n✅ YES side meets criteria!")

        # Check NO side
        if ev_no >= request.min_ev and (1 - p_model) >= (1 - p_mid) + request.rel_margin:
            # If NO side is better than YES, use NO
            if ev_no > ev_yes:
                side = "no"
                ev = ev_no
                ask_price = no_ask
                print(f"\n✅ NO side meets criteria (better than YES)!")

        if side is None or ev is None or ask_price is None:
            # No trade meets criteria
            print(f"\n❌ SKIP: No side meets betting criteria")
            print(f"   Reasons:")
            if yes_ask_prob is not None and ev_yes < request.min_ev:
                print(f"   - YES EV too low: {ev_yes:.4f} < {request.min_ev:.4f}")
            if yes_ask_prob is not None and p_model < p_mid + request.rel_margin:
                print(f"   - YES model prob too low: {p_model:.4f} < {p_mid + request.rel_margin:.4f}")
            if no_ask_prob is not None and ev_no < request.min_ev:
                print(f"   - NO EV too low: {ev_no:.4f} < {request.min_ev:.4f}")
            if no_ask_prob is not None and (1-p_model) < (1-p_mid) + request.rel_margin:
                print(f"   - NO model prob too low: {1-p_model:.4f} < {1-p_mid + request.rel_margin:.4f}")
            return None

        # Step 7: Calculate position size using Kelly criterion
        print(f"\n💰 Position Sizing:")
        print(f"   Side: {side.upper()}")
        print(f"   EV: {ev:.4f}")

        # Kelly fraction: f = edge / odds = ev / (1 - ask_price)
        if side == "yes":
            edge = ev
            odds = 1 - yes_ask_prob
        else:
            edge = ev
            odds = 1 - no_ask_prob

        if odds <= 0:
            kelly_f = 0
            print(f"   ⚠️  Odds <= 0, Kelly = 0")
        else:
            kelly_f = edge / odds
            print(f"   Raw Kelly: f = {edge:.4f} / {odds:.4f} = {kelly_f:.4f}")

        # Apply Kelly fraction multiplier and cap
        kelly_f = kelly_f * request.kelly_frac
        print(f"   After {request.kelly_frac}x multiplier: {kelly_f:.4f}")

        kelly_f = min(kelly_f, request.f_cap)
        print(f"   After cap ({request.f_cap}): {kelly_f:.4f}")

        # Convert to dollar amount (assuming max_exposure_cents is total bankroll)
        bankroll_cents = request.max_exposure_cents
        bet_size_cents = int(kelly_f * bankroll_cents)
        print(f"   Bet size: {kelly_f:.4f} × ${bankroll_cents/100:.2f} = ${bet_size_cents/100:.2f}")

        # Apply hard cap per market
        bet_size_cents = min(bet_size_cents, request.max_bet_per_market_cents)
        print(f"   After hard cap (${request.max_bet_per_market_cents/100:.2f}): ${bet_size_cents/100:.2f}")

        # Calculate contract count
        if ask_price <= 0:
            count = 0
            print(f"   ⚠️  Ask price <= 0, count = 0")
        else:
            count = bet_size_cents // ask_price
            print(f"   Contract count: ${bet_size_cents/100:.2f} / {ask_price}¢ = {count} contracts")

        if count <= 0:
            # Kelly says don't bet
            print(f"\n❌ SKIP: Kelly sizing resulted in 0 contracts")
            return None

        # Step 8: Place bet
        print(f"\n🎯 {'Simulating' if request.simulation_mode else 'Placing'} bet:")
        print(f"   Ticker: {ticker}")
        print(f"   Side: {side.upper()}")
        print(f"   Count: {count}")
        print(f"   Price: {ask_price}¢")

        total_cost = ask_price * count

        try:
            if request.simulation_mode:
                # Simulation mode - don't place actual order
                print(f"   Total cost: ${total_cost/100:.2f}")
                print(f"✅ BET SIMULATED SUCCESSFULLY (no actual order placed)")
                print(f"   🔵 This was a DRY RUN - no money spent")

                return BotExecutionBet(
                    ticker=ticker,
                    side=side,
                    market_integers=sorted(list(market_integers)),
                    model_prob=p_model,
                    market_prob=p_mid,
                    ev=ev,
                    kelly_fraction=kelly_f,
                    count=count,
                    price_cents=ask_price,
                    total_cost_cents=total_cost,
                    success=True
                )
            else:
                # Live mode - place actual order via Kalshi API
                order_response = await kalshi_client.place_order(
                    ticker=ticker,
                    action="buy",
                    side=side,
                    count=count,
                    type="limit",  # Use limit order with the ask price
                    price=ask_price
                )

                print(f"   Total cost: ${total_cost/100:.2f}")
                print(f"✅ BET PLACED SUCCESSFULLY!")
                print(f"   🔴 LIVE ORDER - Real money spent!")
                print(f"   Order ID: {order_response.get('order_id', 'N/A')}")
                print(f"   Status: {order_response.get('status', 'N/A')}")

                return BotExecutionBet(
                    ticker=ticker,
                    side=side,
                    market_integers=sorted(list(market_integers)),
                    model_prob=p_model,
                    market_prob=p_mid,
                    ev=ev,
                    kelly_fraction=kelly_f,
                    count=count,
                    price_cents=ask_price,
                    total_cost_cents=total_cost,
                    success=True
                )

        except Exception as e:
            print(f"❌ BET FAILED: {e}")
            return BotExecutionBet(
                ticker=ticker,
                side=side,
                market_integers=sorted(list(market_integers)),
                model_prob=p_model,
                market_prob=p_mid,
                ev=ev,
                kelly_fraction=kelly_f,
                count=count,
                price_cents=ask_price,
                total_cost_cents=0,
                success=False,
                error=str(e)
            )


# Singleton instance
bot_execution_service = BotExecutionService()
