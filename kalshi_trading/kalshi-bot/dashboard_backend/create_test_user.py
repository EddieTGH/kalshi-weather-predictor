"""
Script to create a test user in the database.

Usage:
    python create_test_user.py
"""
import bcrypt
from database import db
from models import UserCreate


def hash_password(password: str) -> str:
    """Hash a password with bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(password.encode('utf-8'), salt)
    return hashed.decode('utf-8')


def create_test_user():
    """Create a test user with sample credentials."""
    # Initialize database
    db.initialize_schema()

    # Test user credentials
    username = "testuser"
    password = "testpass123"
    kalshi_api_key = "test-api-key"
    kalshi_private_key_path = "/path/to/private_key.pem"

    # Hash password (simulating frontend hashing)
    password_hash = hash_password(password)

    # Create user
    user_data = UserCreate(
        username=username,
        password_hash=password_hash,
        kalshi_api_key=kalshi_api_key,
        kalshi_private_key_path=kalshi_private_key_path
    )

    try:
        user = db.create_user(user_data)
        print(f"✅ Test user created successfully!")
        print(f"   Username: {user.username}")
        print(f"   User ID: {user.id}")
        print(f"   Password (for testing): {password}")
        print(f"   Password Hash: {password_hash}")
        print(f"\nTo login, hash '{password}' with bcrypt on frontend and send the hash.")
    except Exception as e:
        if "duplicate key" in str(e).lower() or "unique" in str(e).lower():
            print(f"⚠️  User '{username}' already exists!")
        else:
            print(f"❌ Error creating user: {e}")


if __name__ == "__main__":
    create_test_user()
