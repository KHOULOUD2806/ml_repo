"""
S3 listing and management operations
"""
from typing import List, Optional
from botocore.exceptions import ClientError


def exists(client, bucket: str, s3_path: str) -> bool:
    """Check if a file exists in S3"""
    try:
        client.head_object(Bucket=bucket, Key=s3_path)
        return True
    except ClientError:
        return False


def list_files(client, bucket: str, prefix: str, max_keys: Optional[int] = None) -> List[str]:
    """List all files with given prefix"""
    try:
        kwargs = {'Bucket': bucket, 'Prefix': prefix}
        if max_keys is not None:
            kwargs['MaxKeys'] = max_keys
        response = client.list_objects_v2(**kwargs)
        if 'Contents' not in response:
            return []
        return [obj['Key'] for obj in response['Contents']]
    except ClientError as e:
        print(f"Error listing files with prefix {prefix}: {e}")
        return []


def delete_file(client, bucket: str, s3_path: str) -> bool:
    """Delete a file from S3"""
    try:
        client.delete_object(Bucket=bucket, Key=s3_path)
        return True
    except ClientError as e:
        print(f"Error deleting {s3_path}: {e}")
        return False

