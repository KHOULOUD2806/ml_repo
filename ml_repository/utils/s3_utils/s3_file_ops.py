"""
S3 file upload/download operations
"""
from pathlib import Path
from botocore.exceptions import ClientError


def upload_file(client, bucket: str, local_path: str, s3_path: str) -> bool:
    """Upload a file to S3"""
    try:
        client.upload_file(local_path, bucket, s3_path)
        return True
    except ClientError as e:
        print(f"Error uploading {local_path} to {s3_path}: {e}")
        return False


def download_file(client, bucket: str, s3_path: str, local_path: str) -> bool:
    """Download a file from S3"""
    try:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, s3_path, local_path)
        return True
    except ClientError as e:
        print(f"Error downloading {s3_path} to {local_path}: {e}")
        return False

