"""
Authentication utilities for Kalshi API.

Kalshi uses RSA-PSS signatures for API authentication. Each request must include:
- KALSHI-ACCESS-KEY: Your API key ID
- KALSHI-ACCESS-SIGNATURE: Base64-encoded RSA-PSS signature
- KALSHI-ACCESS-TIMESTAMP: Unix timestamp in milliseconds

The signature is computed over: timestamp + HTTP_METHOD + path (without query params)
"""

import base64
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.types import PrivateKeyTypes


def load_private_key(key_path: str) -> PrivateKeyTypes:
    """
    Load an RSA private key from a PEM file.

    Args:
        key_path: Path to the PEM-encoded private key file

    Returns:
        The loaded private key object
    """
    with open(key_path, "rb") as f:
        return serialization.load_pem_private_key(
            f.read(),
            password=None,
            backend=default_backend()
        )


def create_signature(private_key: PrivateKeyTypes, timestamp: str, method: str, path: str) -> str:
    """
    Create an RSA-PSS signature for API authentication.

    The message to sign is: timestamp + method + path (without query string)

    Args:
        private_key: The RSA private key
        timestamp: Unix timestamp in milliseconds as string
        method: HTTP method (GET, POST, etc.)
        path: API path (query params are stripped before signing)

    Returns:
        Base64-encoded signature string
    """
    # Strip query parameters before signing
    path_without_query = path.split('?')[0]
    message = f"{timestamp}{method}{path_without_query}".encode('utf-8')

    signature = private_key.sign(
        message,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH
        ),
        hashes.SHA256()
    )

    return base64.b64encode(signature).decode('utf-8')
