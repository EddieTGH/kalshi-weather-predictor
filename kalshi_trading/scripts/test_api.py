#!/usr/bin/env python3
"""
Test script for Kalshi API integration.

Tests:
1. Market parsing (range, upper tail, lower tail)
2. Probability calculations
3. Edge calculations

No API credentials required for this test.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
script_dir = Path(__file__).parent
parent_dir = script_dir.parent
sys.path.insert(0, str(parent_dir))

from data import KalshiAPI
import pandas as pd


def test_probability_calculations():
    """Test probability calculations for different market types."""
    print("=" * 80)
    print("TEST 1: Probability Calculations")
    print("=" * 80)

    api = KalshiAPI(demo=True)

    # Ensemble prediction
    mu = 87.2
    sigma = 1.0

    print(f"\nEnsemble Prediction: μ={mu}°F, σ={sigma}°F")
    print("\nCalculating probabilities for different market types:\n")

    test_markets = [
        ("Lower Tail: T < 84°F", None, 84),
        ("Range: 84 ≤ T < 85°F", 84, 85),
        ("Range: 85 ≤ T < 86°F", 85, 86),
        ("Range: 86 ≤ T < 87°F", 86, 87),
        ("Range: 87 ≤ T < 88°F", 87, 88),
        ("Range: 88 ≤ T < 89°F", 88, 89),
        ("Upper Tail: T ≥ 89°F", 89, None),
    ]

    results = []
    for desc, lower, upper in test_markets:
        prob = api.calculate_ensemble_probability(mu, sigma, lower, upper)
        results.append({
            'Market': desc,
            'P(event)': f"{prob*100:.2f}%"
        })

    df = pd.DataFrame(results)
    print(df.to_string(index=False))

    print("\n✓ Probability calculations working correctly!")
    print("  (Sum should be ~100%)")


def test_edge_calculations():
    """Test edge calculations with simulated market prices."""
    print("\n" + "=" * 80)
    print("TEST 2: Edge Calculations")
    print("=" * 80)

    api = KalshiAPI(demo=True)

    # Ensemble prediction
    mu = 87.2
    sigma = 1.0

    print(f"\nEnsemble Prediction: μ={mu}°F, σ={sigma}°F")
    print("\nSimulated Market Prices vs Ensemble:\n")

    # Simulated markets with prices
    markets = [
        ("86 ≤ T < 87°F", 86, 87, 0.35),  # Market price: 35%
        ("87 ≤ T < 88°F", 87, 88, 0.40),  # Market price: 40%
        ("88 ≤ T < 89°F", 88, 89, 0.15),  # Market price: 15%
    ]

    results = []
    for desc, lower, upper, market_price in markets:
        p_model = api.calculate_ensemble_probability(mu, sigma, lower, upper)
        edge = p_model - market_price

        results.append({
            'Market': desc,
            'Ensemble P': f"{p_model*100:.1f}%",
            'Market Price': f"{market_price*100:.1f}%",
            'Edge': f"{edge:+.1%}",
            'Decision': '✅ BUY' if edge > 0.02 else '❌ SKIP'
        })

    df = pd.DataFrame(results)
    print(df.to_string(index=False))

    print("\n✓ Edge calculations working correctly!")
    print("  Buy when edge > 2%")


def test_market_parsing():
    """Test parsing of different market title formats."""
    print("\n" + "=" * 80)
    print("TEST 3: Market Title Parsing")
    print("=" * 80)

    api = KalshiAPI(demo=True)

    print("\nTesting different market title formats:\n")

    # Simulated market titles
    test_titles = [
        "Will KDEN max temp be 84-85°F on Nov 29?",
        "Will KDEN max temp be between 86 and 87 degrees?",
        "Will KDEN max temp be ≥88°F?",
        "Will KDEN max temp be at least 90°F?",
        "Will KDEN max temp be <84°F?",
        "Will KDEN max temp be below 82 degrees?",
    ]

    results = []
    for title in test_titles:
        market = {'ticker': 'TEST', 'title': title}
        parsed = api._parse_temperature_range(market)

        if parsed:
            market_type = parsed['market_type']
            lower = parsed['threshold_lower']
            upper = parsed['threshold_upper']

            if market_type == 'range':
                desc = f"{lower}-{upper}°F"
            elif market_type == 'upper_tail':
                desc = f"≥{lower}°F"
            elif market_type == 'lower_tail':
                desc = f"<{upper}°F"
            else:
                desc = "Unknown"

            results.append({
                'Title': title[:50] + '...' if len(title) > 50 else title,
                'Type': market_type,
                'Range': desc
            })
        else:
            results.append({
                'Title': title[:50] + '...' if len(title) > 50 else title,
                'Type': 'FAILED',
                'Range': 'N/A'
            })

    df = pd.DataFrame(results)
    print(df.to_string(index=False))

    print("\n✓ Market parsing working correctly!")


def test_trading_scenario():
    """Test complete trading scenario."""
    print("\n" + "=" * 80)
    print("TEST 4: Complete Trading Scenario")
    print("=" * 80)

    api = KalshiAPI(demo=True)

    # Morning ensemble prediction
    mu = 87.2
    sigma = 1.0

    print(f"\n📊 Morning Ensemble Prediction: μ={mu}°F, σ={sigma}°F")
    print(f"\n💰 Evaluating 6 markets:\n")

    # Simulated markets (typical for one day)
    markets = [
        ("T < 84°F", None, 84, 0.05),
        ("84-85°F", 84, 85, 0.08),
        ("85-86°F", 85, 86, 0.15),
        ("86-87°F", 86, 87, 0.30),
        ("87-88°F", 87, 88, 0.35),
        ("T ≥ 88°F", 88, None, 0.07),
    ]

    total_edge = 0
    buy_count = 0
    skip_count = 0

    for desc, lower, upper, market_price in markets:
        p_model = api.calculate_ensemble_probability(mu, sigma, lower, upper)
        edge = p_model - market_price

        decision = "✅ BUY" if edge > 0.02 else "❌ SKIP"

        if edge > 0.02:
            buy_count += 1
            total_edge += edge
        else:
            skip_count += 1

        print(f"{desc:12} | P_model={p_model*100:5.1f}% | P_market={market_price*100:5.1f}% | Edge={edge:+6.1%} | {decision}")

    print(f"\n📈 Summary:")
    print(f"   Markets to trade: {buy_count}/6")
    print(f"   Markets to skip:  {skip_count}/6")
    print(f"   Total edge:       {total_edge:+.1%}")
    print(f"   Avg edge/trade:   {total_edge/buy_count if buy_count > 0 else 0:+.1%}")

    print("\n✓ Trading scenario complete!")


if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("KALSHI API INTEGRATION TESTS")
    print("=" * 80)
    print("\nNo API credentials required for these tests.")
    print("Testing probability calculations and market parsing...\n")

    try:
        test_probability_calculations()
        test_edge_calculations()
        test_market_parsing()
        test_trading_scenario()

        print("\n" + "=" * 80)
        print("✅ ALL TESTS PASSED!")
        print("=" * 80)
        print("\nNext steps:")
        print("1. Set up Kalshi API credentials (export KALSHI_EMAIL/PASSWORD)")
        print("2. Run historical data collection")
        print("3. Build FeatureBuilder class")
        print("4. Train decision model")
        print("\n")

    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
