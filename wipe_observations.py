#!/usr/bin/env python3
"""
Script to wipe observation_times.txt (works with both local file and S3).
"""
import os
from dotenv import load_dotenv

load_dotenv()

from botocore.retries import bucket

def main():
    """Wipe the observation times file."""
    use_s3 = True

    if use_s3:
        # Wipe S3 file
        bucket_name = os.getenv('S3_BUCKET_NAME')
        print(bucket_name)
        print(f"Wiping S3 file: s3://{bucket_name}/observation_times.txt")

        import boto3
        s3_client = boto3.client('s3')

        # Overwrite with empty content
        s3_client.put_object(
            Bucket=bucket_name,
            Key='observation_times.txt',
            Body=b'',
            ContentType='text/plain'
        )
        print("✓ S3 file wiped successfully")
    # else:
    #     # Wipe local file
    #     local_file = "observation_times.txt"
    #     print(f"Wiping local file: {local_file}")

    #     with open(local_file, 'w') as f:
    #         f.write('')

    #     print("✓ Local file wiped successfully")

if __name__ == '__main__':
    main()
