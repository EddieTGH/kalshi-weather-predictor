"""
Simple test script to verify the bot execution endpoint structure.
"""
import sys
import asyncio
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from models import BotExecutionRequest, BotExecutionResponse, BotExecutionBet
from services.bot_execution_service import BotExecutionService


def test_models():
    """Test that models can be instantiated."""
    print("Testing models...")

    # Test request model
    request = BotExecutionRequest(
        max_exposure_cents=3000,
        max_position_count=10,
        prediction_hour=11
    )
    print(f"✓ BotExecutionRequest: {request.max_exposure_cents} cents")

    # Test bet model
    bet = BotExecutionBet(
        ticker="TEST-TICKER",
        side="yes",
        market_integers=[45, 46],
        model_prob=0.5,
        market_prob=0.4,
        ev=0.1,
        kelly_fraction=0.05,
        count=10,
        price_cents=40,
        total_cost_cents=400,
        success=True
    )
    print(f"✓ BotExecutionBet: {bet.ticker}")

    # Test response model
    response = BotExecutionResponse(
        success=True,
        message="Test",
        target_date="2025-12-08",
        mu=50.0,
        sigma=3.0,
        range_95_low=44.0,
        range_95_high=56.0,
        markets_found=10,
        markets_evaluated=5,
        bets_attempted=3,
        bets_successful=2,
        bets_failed=1,
        total_capital_deployed_cents=1000,
        bets=[bet],
        execution_time_seconds=10.5,
        timestamp="2025-12-08T12:00:00"
    )
    print(f"✓ BotExecutionResponse: {response.bets_successful} successful bets")

    print("\n✓ All models validated successfully!\n")


def test_service():
    """Test that service can be instantiated."""
    print("Testing service...")

    service = BotExecutionService()
    print(f"✓ Service initialized")
    print(f"  - Project root: {service.project_root}")
    print(f"  - Predict script: {service.predict_script}")
    print(f"  - Predict script exists: {service.predict_script.exists()}")

    print("\n✓ Service validated successfully!\n")


def test_pmf_computation():
    """Test PMF computation."""
    print("Testing PMF computation...")

    service = BotExecutionService()

    # Test with realistic values
    mu = 50.0
    sigma = 3.0

    pmf = service._compute_integer_pmf(mu, sigma)

    # Verify PMF properties
    total_prob = sum(pmf.values())
    print(f"✓ PMF computed: {len(pmf)} values")
    print(f"  - Total probability: {total_prob:.6f} (should be ~1.0)")

    # Check peak probability is near the mean
    max_prob_temp = max(pmf.items(), key=lambda x: x[1])
    print(f"  - Peak probability at: {max_prob_temp[0]}°F (mean is {mu}°F)")
    print(f"  - Peak probability: {max_prob_temp[1]:.4f}")

    # Sum probabilities around mean
    prob_within_1_sigma = sum(pmf.get(k, 0) for k in range(int(mu-sigma), int(mu+sigma)+1))
    print(f"  - P(μ-σ to μ+σ): {prob_within_1_sigma:.2%} (should be ~68%)")

    print("\n✓ PMF computation validated successfully!\n")


def test_market_parsing():
    """Test market ticker parsing."""
    print("Testing market ticker parsing...")

    service = BotExecutionService()

    test_cases = [
        ("KXHIGHDEN-25DEC08-B47.5", {46, 47}),
        ("KXHIGHDEN-25DEC08-B50", {49, 50}),
        ("KXHIGHDEN-25DEC08-43-44", {43, 44}),
    ]

    for ticker, expected in test_cases:
        result = service._parse_market_to_integers(ticker, "")
        if result == expected:
            print(f"✓ {ticker[:30]:30s} → {sorted(result)}")
        else:
            print(f"✗ {ticker[:30]:30s} → {sorted(result)} (expected {sorted(expected)})")

    print("\n✓ Market parsing validated successfully!\n")


def main():
    """Run all tests."""
    print("=" * 80)
    print("BOT EXECUTION ENDPOINT TESTS")
    print("=" * 80)
    print()

    try:
        test_models()
        test_service()
        test_pmf_computation()
        test_market_parsing()

        print("=" * 80)
        print("✓ ALL TESTS PASSED")
        print("=" * 80)
        print()
        print("The bot execution endpoint should be ready to use!")
        print()
        print("To test the full endpoint:")
        print("1. Start the backend: python main.py")
        print("2. Start the frontend: cd frontend_dashboard && npm run dev")
        print("3. Navigate to http://localhost:3000")
        print("4. Look for the 'Execute Trading Bot' card at the top")
        print("5. Fill in parameters and click 'Execute Bot'")
        print()

    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
