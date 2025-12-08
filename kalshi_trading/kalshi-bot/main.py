from src.bot import Bot
from src.strategies import PennyPicker

# Create bot with $5 spending cap, max 10 concurrent positions, and verbosity=1 (normal logging)
# verbosity: 0=minimal (errors + fills + P&L), 1=normal (+ orders + signals), 2=verbose (everything)
bot = Bot(max_exposure_cents=1000, max_position_count=10, verbosity=1)

# Add strategy: Buy NCAA games at 1¢, sell at 2¢
# min_hours=-1 allows trading on games up to 1 hour into play (before halftime)
# purchase=(10, 'contracts') buys 10 contracts per trade
# Alternative: purchase=(0.10, 'dollars') would buy $0.10 worth of contracts
bot.add(PennyPicker(
    target_prefix="KXNCAAMBGAME",
    buy=1,
    sell=2,
    purchase=(2, 'dollars'),  
    min_hours=3,  
    max_hours=24
))

bot.add(PennyPicker(
    target_prefix="KXNCAAWBGAME",
    buy=1,
    sell=2,
    purchase=(2, 'dollars'),  # or (0.10, 'dollars')
    min_hours=3,  # Trade on games up to 1 hour into play
    max_hours=24
))

bot.add(PennyPicker(
    target_prefix="KXNCAAFGAME",
    buy=1,
    sell=2,
    purchase=(0.5, 'dollars'),  # or (0.10, 'dollars')
    min_hours=3,  # Trade on games up to 1 hour into play
    max_hours=24
))

# Run only if executed directly (not imported)
if __name__ == "__main__":
    bot.run()
