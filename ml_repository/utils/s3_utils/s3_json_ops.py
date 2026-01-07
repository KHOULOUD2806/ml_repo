"""
S3 JSON operations
"""
import json
from typing import Optional, Dict, List
from botocore.exceptions import ClientError


def upload_json(client, bucket: str, data: Dict, s3_path: str) -> bool:
    """Upload JSON data to S3"""
    try:
        client.put_object(
            Bucket=bucket, Key=s3_path,
            Body=json.dumps(data, indent=2, ensure_ascii=False),
            ContentType='application/json'
        )
        return True
    except ClientError as e:
        print(f"Error uploading JSON to {s3_path}: {e}")
        return False


def download_json(client, bucket: str, s3_path: str) -> Optional[Dict]:
    """Download JSON data from S3"""
    try:
        response = client.get_object(Bucket=bucket, Key=s3_path)
        return json.loads(response['Body'].read())
    except ClientError as e:
        print(f"Error downloading JSON from {s3_path}: {e}")
        return None


def upload_jsonl(client, bucket: str, data: List[Dict], s3_path: str) -> bool:
    """Upload JSONL data to S3"""
    try:
        jsonl_content = '\n'.join([json.dumps(item, ensure_ascii=False) for item in data])
        client.put_object(
            Bucket=bucket, Key=s3_path,
            Body=jsonl_content.encode('utf-8'),
            ContentType='application/x-ndjson'
        )
        return True
    except Exception as e:
        print(f"Error uploading JSONL to {s3_path}: {e}")
        return False


def download_jsonl(client, bucket: str, s3_path: str) -> List[Dict]:
    """Download JSONL data from S3"""
    try:
        response = client.get_object(Bucket=bucket, Key=s3_path)
        content = response['Body'].read().decode('utf-8')
        return [json.loads(line) for line in content.strip().split('\n') if line]
    except Exception as e:
        print(f"Error downloading JSONL from {s3_path}: {e}")
        return []

