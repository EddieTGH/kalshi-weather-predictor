"""
Weather prediction betting bot.

This bot uses the ensemble weather prediction model to bet on Kalshi temperature markets.

Two-part strategy:
1. Periodically runs ensemble model to predict temperature
2. Calculates probabilities for temperature range markets
3. Places/adjusts bets based on edge
4. Monitors NWS 5-minute observations for threshold crossings
5. Sells YES positions immediately when temp exceeds threshold
"""
from src.bot import Bot
from src.strategies import WeatherStrategy

# Create bot with $10 spending cap, max 5 concurrent positions, and verbosity=1 (normal logging)
# verbosity: 0=minimal (errors + fills + P&L), 1=normal (+ orders + signals), 2=verbose (everything)
bot = Bot(max_exposure_cents=1000, max_position_count=5, verbosity=1)

# Add weather strategy
# - Runs ensemble prediction every 1 hour
# - Polls NWS observations every 5 minutes (300 seconds)
# - Requires minimum 5% edge to place bet
# - Maximum $1.00 per position
bot.add(WeatherStrategy(
    location="DEN",
    prediction_interval_hours=1,
    nws_poll_interval_seconds=300,  # 5 minutes
    min_edge=0.05,  # 5% minimum edge
    max_position_size_cents=100,  # $1.00 max per position
    verbosity=1
))

# Run only if executed directly (not imported)
if __name__ == "__main__":
    bot.run()
