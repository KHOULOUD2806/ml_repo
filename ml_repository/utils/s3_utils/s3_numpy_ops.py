"""
S3 NumPy array operations
"""
import io
from typing import Optional
import numpy as np
from botocore.exceptions import ClientError


def upload_npy(client, bucket: str, array: np.ndarray, s3_path: str) -> bool:
    """Upload NumPy array to S3"""
    try:
        buffer = io.BytesIO()
        np.save(buffer, array)
        buffer.seek(0)
        client.put_object(
            Bucket=bucket, Key=s3_path,
            Body=buffer.getvalue(),
            ContentType='application/octet-stream'
        )
        return True
    except Exception as e:
        print(f"Error uploading NumPy array to {s3_path}: {e}")
        return False


def download_npy(client, bucket: str, s3_path: str) -> Optional[np.ndarray]:
    """Download NumPy array from S3"""
    try:
        response = client.get_object(Bucket=bucket, Key=s3_path)
        buffer = io.BytesIO(response['Body'].read())
        return np.load(buffer)
    except Exception as e:
        print(f"Error downloading NumPy array from {s3_path}: {e}")
        return None

