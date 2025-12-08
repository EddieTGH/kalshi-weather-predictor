"""
Test script to verify positions API endpoints are working correctly.
Run this to check if the positions and resting orders endpoints return valid data.
"""
import asyncio
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(__file__))

from services.kalshi_service import kalshi_service
from uuid import UUID


async def test_positions_endpoint():
    """Test the positions endpoint with a user ID."""

    print("=" * 60)
    print("Testing Positions API Endpoints")
    print("=" * 60)

    # You need to provide a valid user ID from your database
    # Replace this with an actual user ID
    print("\n⚠️  You need to provide a valid user_id to test.")
    print("To test:")
    print("1. Get a user ID from your database")
    print("2. Update this script with: test_user_id = UUID('your-user-id-here')")
    print("3. Run: python test_positions_endpoint.py\n")

    # Uncomment and add your user ID here:
    # test_user_id = UUID('your-user-id-here')

    # try:
    #     print("\n📊 Fetching active positions...")
    #     positions = await kalshi_service.get_active_positions(test_user_id)
    #
    #     print(f"\n✅ Found {len(positions)} active positions")
    #
    #     if positions:
    #         print("\nFirst position details:")
    #         pos = positions[0]
    #         print(f"  Ticker: {pos.get('ticker')}")
    #         print(f"  Market Title: {pos.get('market_title')}")
    #         print(f"  Side: {pos.get('side')}")
    #         print(f"  Contracts: {pos.get('contracts')}")
    #         print(f"  Last Price: {pos.get('last_price')}¢")
    #         print(f"  Avg Price: {pos.get('avg_price')}¢")
    #         print(f"  Cost: ${pos.get('cost', 0) / 100:.2f}")
    #         print(f"  Market Value: ${pos.get('market_value', 0) / 100:.2f}")
    #         print(f"  Total P&L: ${pos.get('total_pnl', 0) / 100:.2f}")
    #         print(f"  Total Return: {pos.get('total_return_pct', 0):.1f}%")
    #
    #     print("\n📋 Fetching resting orders...")
    #     orders = await kalshi_service.get_resting_orders(test_user_id)
    #
    #     print(f"\n✅ Found {len(orders)} resting orders")
    #
    #     if orders:
    #         print("\nFirst order details:")
    #         order = orders[0]
    #         print(f"  Ticker: {order.get('ticker')}")
    #         print(f"  Market Title: {order.get('market_title')}")
    #         print(f"  Side: {order.get('side')}")
    #         print(f"  Action: {order.get('action')}")
    #         print(f"  Count: {order.get('count')}")
    #         print(f"  Order Price: {order.get('order_price')}¢")
    #         print(f"  Total Cost: ${order.get('total_cost', 0) / 100:.2f}")
    #         print(f"  Last Price: {order.get('last_price')}¢")
    #
    #     print("\n" + "=" * 60)
    #     print("✅ All tests passed!")
    #     print("=" * 60)
    #
    # except Exception as e:
    #     print(f"\n❌ Error testing endpoints: {e}")
    #     import traceback
    #     traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(test_positions_endpoint())
