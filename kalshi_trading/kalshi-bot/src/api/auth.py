import time
import base64
from pathlib import Path

from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.backends import default_backend
from cryptography.exceptions import InvalidSignature

class KalshiAuth:
    """
    handles RSA-PSS signing for kalshi REST and websocket APIs.
    References: https://docs.kalshi.com/getting_started/api_keys
    """

    def __init__(self, key_id: str, private_key_path: str):
        self.key_id = key_id
        self.private_key_path = private_key_path
        self.private_key = self._load_private_key()

    def _load_private_key(self) -> rsa.RSAPrivateKey:
        """
        loads and validates a private key stored in a file.
        code directly from kalshi api keys reference.
        """
        with open(self.private_key_path, "rb") as key_file:
            private_key = serialization.load_pem_private_key(
                key_file.read(),
                password=None,
                backend=default_backend()
            )
        return private_key
    
    def _sign_message(self, message: str) -> str:
        """
        loads and validates a private key stored in a file.
        code directly from kalshi api keys reference.
        """
        message = message.encode('utf-8')
        try:
            signature = self.private_key.sign(
                message,
                padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()),
                    salt_length=padding.PSS.DIGEST_LENGTH
                ),
                hashes.SHA256()
            )
            return base64.b64encode(signature).decode('utf-8')
        except InvalidSignature as e:
            raise ValueError("RSA sign PSS failed") from e
        
    def get_rest_headers(self, method: str, path: str) -> dict[str, str]:
        """
        generates the header used to sign a REST API request

        args:
            method: HTTP method (e.g. "GET", "POST", ...)
            path:   API path (e.g. "trade-api/v2/markets")
        """
        timestamp_ms = str(int(time.time() * 1000))

        # strip query parameters if necessary
        clean_path = path.split('?')[0]

        # construct payload
        payload = f"{timestamp_ms}{method.upper()}{clean_path}"
        
        # sign
        signature = self._sign_message(payload)

        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-SIGNATURE": signature,
            "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
            "Content-Type": "application/json"
        }
    
    def get_websocket_auth(self) -> dict[str, str]:
        """
        websockets sign a specific, static path.
        """
        timestamp_ms = str(int(time.time() * 1000))
        method = "GET"
        path = "/trade-api/ws/v2"
        
        payload = f"{timestamp_ms}{method}{path}"
        signature = self._sign_message(payload)
        
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-SIGNATURE": signature,
            "KALSHI-ACCESS-TIMESTAMP": timestamp_ms
        }