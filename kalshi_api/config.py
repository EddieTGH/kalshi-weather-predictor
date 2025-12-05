"""
Configuration settings for Kalshi API.

This module centralizes all configuration values including API credentials,
endpoints, and environment settings.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Credentials
API_KEY_ID = os.getenv('API_KEY')

PRIVATE_KEY_PATH = os.getenv('PRIVATE_KEY_PATH')

# API Endpoints
# Demo API for testing (no real money)
DEMO_BASE_URL = 'https://demo-api.kalshi.co'

# Production API (real trading)
PROD_BASE_URL = 'https://api.elections.kalshi.com'

# Elections/public data API (no auth needed for market data)
PUBLIC_BASE_URL = 'https://api.elections.kalshi.com'

# Default to demo for safety
BASE_URL = PROD_BASE_URL

# API version path
API_VERSION = '/trade-api/v2'
