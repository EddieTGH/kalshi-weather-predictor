"""
Kelly Criterion for optimal bet sizing on Kalshi markets.
"""


def calculate_kelly_fraction(
    model_prob: float,
    market_price_cents: int,
    kelly_multiplier: float = 0.25
) -> float:
    """
    Calculate Kelly Criterion fraction for a Kalshi bet.

    Kelly formula for binary markets:
        f* = (p * (100 - price) - (1 - p) * price) / (100 - price)
        f* = (100*p - price) / (100 - price)

    Where:
        p = model probability
        price = market price in cents
        f* = fraction of bankroll to bet

    Args:
        model_prob: Model probability (0-1)
        market_price_cents: Market price in cents (1-99)
        kelly_multiplier: Fraction of Kelly to use (default 0.25 for quarter-Kelly)
                         Lower values reduce variance at cost of growth rate

    Returns:
        Kelly fraction (0-1) representing fraction of bankroll to bet
        Returns 0 if no edge or negative edge
    """
    if model_prob <= 0 or model_prob >= 1:
        return 0.0

    if market_price_cents <= 0 or market_price_cents >= 100:
        return 0.0

    # Kelly formula
    numerator = 100 * model_prob - market_price_cents
    denominator = 100 - market_price_cents

    if denominator == 0:
        return 0.0

    kelly_fraction = numerator / denominator

    # Only bet if Kelly is positive (we have edge)
    if kelly_fraction <= 0:
        return 0.0

    # Apply Kelly multiplier (e.g., quarter-Kelly for reduced variance)
    adjusted_kelly = kelly_fraction * kelly_multiplier

    # Cap at 100% of bankroll (shouldn't happen with quarter-Kelly)
    return min(adjusted_kelly, 1.0)


def calculate_bet_size(
    model_prob: float,
    market_price_cents: int,
    available_capital_cents: int,
    kelly_multiplier: float = 0.25,
    min_bet_cents: int = 1,
    max_bet_cents: int = None
) -> tuple[int, float]:
    """
    Calculate optimal bet size in cents using Kelly Criterion.

    Args:
        model_prob: Model probability (0-1)
        market_price_cents: Market price in cents
        available_capital_cents: Available capital to bet with (cents)
        kelly_multiplier: Fraction of Kelly to use (default 0.25)
        min_bet_cents: Minimum bet size (default 1 cent)
        max_bet_cents: Maximum bet size (optional cap)

    Returns:
        Tuple of (bet_size_cents, kelly_fraction)
    """
    kelly_fraction = calculate_kelly_fraction(
        model_prob,
        market_price_cents,
        kelly_multiplier
    )

    # Calculate bet size
    bet_size_cents = int(available_capital_cents * kelly_fraction)

    # Apply minimum bet
    if bet_size_cents > 0 and bet_size_cents < min_bet_cents:
        bet_size_cents = min_bet_cents

    # Apply maximum bet cap if specified
    if max_bet_cents is not None:
        bet_size_cents = min(bet_size_cents, max_bet_cents)

    return bet_size_cents, kelly_fraction


def calculate_contract_count(
    bet_size_cents: int,
    market_price_cents: int
) -> int:
    """
    Calculate number of contracts to buy given bet size and price.

    Args:
        bet_size_cents: Total amount to bet in cents
        market_price_cents: Price per contract in cents

    Returns:
        Number of contracts to buy (minimum 1 if bet_size > 0)
    """
    if bet_size_cents <= 0 or market_price_cents <= 0:
        return 0

    count = bet_size_cents // market_price_cents

    # If we have money to bet but it's less than one contract, buy 1
    if count == 0 and bet_size_cents > 0:
        count = 1

    return count
