#!/usr/bin/env python3
"""
Debug Kalshi API connection issues.
Tests different API endpoints to find the correct one.
"""

import requests
import json

print("Testing Kalshi API Endpoints")
print("=" * 80)

# Test different base URLs and API versions
endpoints_to_test = [
    "https://api.elections.kalshi.com/trade-api/v2",
    "https://api.elections.kalshi.com/trade-api/v3",
    "https://api.elections.kalshi.com/v2",
    "https://trading-api.kalshi.com/trade-api/v2",
    "https://demo-api.kalshi.co/trade-api/v2",
]

for base_url in endpoints_to_test:
    print(f"\nTesting: {base_url}")
    print("-" * 80)

    # Test /exchange/status endpoint (usually public)
    try:
        response = requests.get(f"{base_url}/exchange/status", timeout=5)
        print(f"  Status endpoint: {response.status_code}")
        if response.status_code == 200:
            print(f"  ✓ Working! Response: {response.json()}")
    except Exception as e:
        print(f"  ✗ Error: {e}")

    # Test /markets endpoint (usually public)
    try:
        response = requests.get(f"{base_url}/markets", timeout=5, params={'limit': 1})
        print(f"  Markets endpoint: {response.status_code}")
        if response.status_code == 200:
            print(f"  ✓ Working!")
    except Exception as e:
        print(f"  ✗ Error: {e}")

print("\n" + "=" * 80)
print("\nNow testing LOGIN endpoint...")
print("=" * 80)

email = input("\nEnter your Kalshi email: ")
password = input("Enter your password (hidden): ")

# Test login with different endpoints
for base_url in endpoints_to_test:
    print(f"\nTrying login at: {base_url}/login")
    try:
        response = requests.post(
            f"{base_url}/login",
            json={"email": email, "password": password},
            timeout=5
        )
        print(f"  Status: {response.status_code}")
        print(f"  Response: {response.text[:200]}")

        if response.status_code == 200:
            print(f"  ✓✓✓ SUCCESS! This is the correct endpoint!")
            print(f"  Token: {response.json().get('token', 'N/A')[:20]}...")
            break
    except Exception as e:
        print(f"  Error: {e}")

print("\n" + "=" * 80)
