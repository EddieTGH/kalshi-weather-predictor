"""
Module for handling persistent storage (local file or AWS S3).
"""
import os


class StorageHandler:
    """Handles writing observation logs to local file or S3."""

    def __init__(self, use_s3=False, bucket_name=None, s3_key=None):
        """
        Initialize storage handler.

        Args:
            use_s3: If True, use S3; otherwise use local file
            bucket_name: S3 bucket name (required if use_s3=True)
            s3_key: S3 object key/path (default: "observation_times.txt")
        """
        self.use_s3 = use_s3
        self.bucket_name = bucket_name
        self.s3_key = s3_key or "observation_times.txt"
        self.local_file = "observation_times.txt"

        if self.use_s3:
            try:
                import boto3
                self.s3_client = boto3.client('s3')
                print(f"✓ S3 storage initialized: s3://{bucket_name}/{self.s3_key}")
            except ImportError:
                raise ImportError("boto3 is required for S3 storage. Install with: pip install boto3")
        else:
            print(f"✓ Local file storage: {self.local_file}")

    def append(self, content):
        """
        Append content to storage.

        Args:
            content: String content to append
        """
        if self.use_s3:
            self._append_s3(content)
        else:
            self._append_local(content)

    def _append_local(self, content):
        """Append to local file."""
        with open(self.local_file, 'a') as f:
            f.write(content + "\n")

    def _append_s3(self, content):
        """Append to S3 object."""
        try:
            # Download existing content
            try:
                response = self.s3_client.get_object(Bucket=self.bucket_name, Key=self.s3_key)
                existing_content = response['Body'].read().decode('utf-8')
            except self.s3_client.exceptions.NoSuchKey:
                # File doesn't exist yet
                existing_content = ""

            # Append new content
            updated_content = existing_content + content + "\n"

            # Upload back to S3
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=self.s3_key,
                Body=updated_content.encode('utf-8'),
                ContentType='text/plain'
            )

        except Exception as e:
            print(f"⚠ Error writing to S3: {e}")
            # Fallback to local file
            print(f"Falling back to local file storage")
            self._append_local(content)

    def read_all(self):
        """
        Read all content from storage.

        Returns:
            str: All content
        """
        if self.use_s3:
            return self._read_s3()
        else:
            return self._read_local()

    def _read_local(self):
        """Read from local file."""
        try:
            with open(self.local_file, 'r') as f:
                return f.read()
        except FileNotFoundError:
            return ""

    def _read_s3(self):
        """Read from S3."""
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=self.s3_key)
            return response['Body'].read().decode('utf-8')
        except self.s3_client.exceptions.NoSuchKey:
            return ""
        except Exception as e:
            print(f"⚠ Error reading from S3: {e}")
            return ""


def get_storage_handler():
    """
    Factory function to create appropriate storage handler based on environment.

    Checks for S3 environment variables:
    - USE_S3=true
    - S3_BUCKET_NAME=your-bucket
    - AWS_ACCESS_KEY_ID (set automatically by Heroku if using AWS addon)
    - AWS_SECRET_ACCESS_KEY (set automatically by Heroku if using AWS addon)

    Returns:
        StorageHandler instance
    """
    use_s3 = os.getenv('USE_S3', 'false').lower() == 'true'
    bucket_name = os.getenv('S3_BUCKET_NAME')

    if use_s3:
        if not bucket_name:
            raise ValueError("S3_BUCKET_NAME environment variable is required when USE_S3=true")
        return StorageHandler(use_s3=True, bucket_name=bucket_name)
    else:
        return StorageHandler(use_s3=False)
