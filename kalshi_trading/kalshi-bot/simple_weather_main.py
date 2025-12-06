"""
Simplified Weather Betting Bot

Simple, reliable bot that:
1. Runs prediction once per day at 11 AM
2. Converts forecast to integer PMF
3. Calculates EV and places bets using Kelly criterion
4. Monitors 5-minute NWS observations
5. Exits positions when temp crosses thresholds
6. Logs everything for frontend display

This is the production bot optimized for reliability.
"""
from src.bot import Bot
from src.strategies import SimplifiedWeatherStrategy

# Create bot
# - $30 max exposure (conservative for real trading)
# - 10 max concurrent positions
# - Normal verbosity
bot = Bot(
    max_exposure_cents=3000,  # $30.00 total capital allocation
    max_position_count=10,
    verbosity=1
)

# Add simplified weather strategy with integer PMF and EV-based logic
bot.add(SimplifiedWeatherStrategy(
    location="DEN",
    prediction_hour=11,  # Run at 11 AM Denver time
    nws_poll_interval_seconds=300,  # Poll NWS every 5 minutes

    # Decision criteria
    min_ev=0.01,  # Minimum 1¢ expected value per $1 bet
    rel_margin=0.02,  # Model prob must exceed market by 2%

    # Kelly sizing
    kelly_frac=0.5,  # Half-Kelly (conservative)
    f_cap=0.02,  # Max 2% of bankroll per single trade

    # Market normalization (OFF by default)
    enable_market_normalization=False,  # Don't normalize market probs

    # Hard caps
    max_bet_per_market_cents=200,  # Hard cap $2 per market

    verbosity=1
))

# Run bot
if __name__ == "__main__":
    print("=" * 80)
    print("🤖 SIMPLIFIED WEATHER BETTING BOT (Integer PMF + EV Logic)")
    print("=" * 80)
    print()
    print("Schedule:")
    print("  - 11:00 AM Denver: Run ensemble prediction")
    print("  - 11:01 AM Denver: Compute integer PMF and evaluate all markets")
    print("  - 11:02 AM Denver: Place all bets for the day")
    print("  - Every 5 min: Check NWS observations")
    print("  - Auto-exit: Sell positions when temp crosses thresholds")
    print()
    print("Configuration:")
    print("  - Max Exposure: $30.00 (total capital)")
    print("  - Max Positions: 10")
    print("  - Min EV: 1¢ per $1 (0.01)")
    print("  - Relative Margin: 2% (model must exceed market by 2%)")
    print("  - Kelly Fraction: 0.5 (half-Kelly)")
    print("  - Kelly Cap: 2% max per trade (f_cap)")
    print("  - Hard Cap Per Market: $2.00")
    print("  - Market Normalization: OFF (uses raw prices)")
    print()
    print("Decision Logic:")
    print("  1. Convert forecast (μ, σ) → integer PMF")
    print("  2. Parse market → integer temperature set")
    print("  3. Compute p_model = Σ PMF[k] for k in market set")
    print("  4. Compute p_mid from market ask prices (no normalization)")
    print("  5. Calculate EV = p_model - ask_price (using raw prices)")
    print("  6. BUY YES if: EV >= min_ev AND p_model >= p_mid + rel_margin")
    print("  7. BUY NO if: EV >= min_ev AND p_model <= p_mid - rel_margin")
    print("  8. Size using fractional Kelly with cap")
    print()
    print("Frontend Data:")
    print("  - Location: kalshi_trading/kalshi-bot/frontend_data/")
    print("  - predictions.jsonl: Ensemble predictions")
    print("  - observations.jsonl: NWS 5-min observations")
    print("  - signals.jsonl: Trade signals (includes EV, p_model, p_mid)")
    print("  - active_positions.json: Current positions")
    print("  - position_history.jsonl: Completed trades")
    print("  - config.json: Bot configuration")
    print("  - pnl.json: P&L summary")
    print()
    print("=" * 80)
    print("Press Ctrl+C to stop")
    print("=" * 80)
    print()

    bot.run()
