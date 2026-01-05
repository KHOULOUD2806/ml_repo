"""
S3 client for interacting with S3 storage
"""
import boto3
from typing import Optional, Dict, List
import numpy as np

# Try to load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from utils.s3_utils.s3_config import load_s3_config
from utils.s3_utils.s3_file_ops import upload_file, download_file
from utils.s3_utils.s3_json_ops import upload_json, download_json, upload_jsonl, download_jsonl
from utils.s3_utils.s3_numpy_ops import upload_npy, download_npy
from utils.s3_utils.s3_listing import exists, list_files, delete_file


class S3Client:
    """Client for interacting with S3 storage"""
    
    def __init__(self, endpoint_url: Optional[str] = None,
                 access_key_id: Optional[str] = None,
                 secret_access_key: Optional[str] = None,
                 bucket: Optional[str] = None):
        """Initialize S3 client"""
        self.endpoint_url, self.access_key_id, self.secret_access_key, self.bucket = \
            load_s3_config(endpoint_url, access_key_id, secret_access_key, bucket)
        self.client = boto3.client(
            's3', endpoint_url=self.endpoint_url,
            aws_access_key_id=self.access_key_id,
            aws_secret_access_key=self.secret_access_key
        )
    
    def upload_file(self, local_path: str, s3_path: str) -> bool:
        """Upload a file to S3"""
        return upload_file(self.client, self.bucket, local_path, s3_path)
    
    def download_file(self, s3_path: str, local_path: str) -> bool:
        """Download a file from S3"""
        return download_file(self.client, self.bucket, s3_path, local_path)
    
    def upload_json(self, data: Dict, s3_path: str) -> bool:
        """Upload JSON data to S3"""
        return upload_json(self.client, self.bucket, data, s3_path)
    
    def download_json(self, s3_path: str) -> Optional[Dict]:
        """Download JSON data from S3"""
        return download_json(self.client, self.bucket, s3_path)
    
    def upload_npy(self, array: np.ndarray, s3_path: str) -> bool:
        """Upload NumPy array to S3"""
        return upload_npy(self.client, self.bucket, array, s3_path)
    
    def download_npy(self, s3_path: str) -> Optional[np.ndarray]:
        """Download NumPy array from S3"""
        return download_npy(self.client, self.bucket, s3_path)
    
    def upload_jsonl(self, data: List[Dict], s3_path: str) -> bool:
        """Upload JSONL data to S3"""
        return upload_jsonl(self.client, self.bucket, data, s3_path)
    
    def download_jsonl(self, s3_path: str) -> List[Dict]:
        """Download JSONL data from S3"""
        return download_jsonl(self.client, self.bucket, s3_path)
    
    def exists(self, s3_path: str) -> bool:
        """Check if a file exists in S3"""
        return exists(self.client, self.bucket, s3_path)
    
    def list_files(self, prefix: str, max_keys: Optional[int] = None) -> List[str]:
        """List all files with given prefix"""
        return list_files(self.client, self.bucket, prefix, max_keys)
    
    def delete_file(self, s3_path: str) -> bool:
        """Delete a file from S3"""
        return delete_file(self.client, self.bucket, s3_path)
    
    def get_presigned_url(self, s3_path: str, expiration: int = 3600) -> str:
        """
        Generate a presigned URL for S3 object
        
        Args:
            s3_path: S3 path to the object
            expiration: URL expiration time in seconds (default: 1 hour)
        
        Returns:
            Presigned URL string
        """
        try:
            url = self.client.generate_presigned_url(
                'get_object',
                Params={'Bucket': self.bucket, 'Key': s3_path},
                ExpiresIn=expiration
            )
            return url
        except Exception as e:
            # Fallback to S3 URL if presigned fails
            return f"s3://{self.bucket}/{s3_path}"

