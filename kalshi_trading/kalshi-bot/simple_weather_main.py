"""
Simplified Weather Betting Bot

Simple, reliable bot that:
1. Runs prediction once per day at 11 AM
2. Places bets using Kelly criterion
3. Monitors 5-minute NWS observations
4. Exits YES positions when temp crosses threshold
5. Logs everything for frontend display

This is the production bot optimized for reliability.
"""
from src.bot import Bot
from src.strategies import SimplifiedWeatherStrategy

# Create bot
# - $50 max exposure (increase once tested)
# - 10 max concurrent positions
# - Normal verbosity
bot = Bot(
    max_exposure_cents=5000,  # $50.00
    max_position_count=10,
    verbosity=1
)

# Add simplified weather strategy
bot.add(SimplifiedWeatherStrategy(
    location="DEN",
    prediction_hour=11,  # Run at 11 AM
    nws_poll_interval_seconds=300,  # Poll NWS every 5 minutes
    min_edge=0.05,  # 5% minimum edge
    kelly_multiplier=0.25,  # Quarter-Kelly for safety
    max_bet_per_market_cents=200,  # Max $2 per market
    verbosity=1
))

# Run bot
if __name__ == "__main__":
    print("=" * 80)
    print("🤖 SIMPLIFIED WEATHER BETTING BOT")
    print("=" * 80)
    print()
    print("Schedule:")
    print("  - 11:00 AM: Run ensemble prediction")
    print("  - 11:01 AM: Place all bets for the day")
    print("  - Every 5 min: Check NWS observations")
    print("  - Auto-exit: Sell YES positions when temp crosses threshold")
    print()
    print("Configuration:")
    print("  - Max Exposure: $50.00")
    print("  - Max Positions: 10")
    print("  - Min Edge: 5%")
    print("  - Kelly Multiplier: 0.25 (quarter-Kelly)")
    print("  - Max Bet Per Market: $2.00")
    print()
    print("Frontend Data:")
    print("  - Location: kalshi_trading/kalshi-bot/frontend_data/")
    print("  - predictions.jsonl: Ensemble predictions")
    print("  - observations.jsonl: NWS 5-min observations")
    print("  - signals.jsonl: Trade signals")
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
