"""
Download operations for labeling system
"""
from typing import List, Dict, Optional
import io
import csv
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("labeling_download", level="INFO")


def download_labels_from_s3(s3_client: S3Client, labels_prefix: str,
                           version: str) -> List[Dict]:
    """
    Download labeled pairs from S3
    
    Args:
        s3_client: S3 client instance
        labels_prefix: S3 prefix for labels
        version: Version to download
    
    Returns:
        List of labeled pairs
    """
    # Try to find the file
    files = s3_client.list_files(f"{labels_prefix}/")
    
    # Look for training_data_<version>.*
    labels_file = None
    for file_path in files:
        if f"training_data_{version}" in file_path:
            labels_file = file_path
            break
    
    if not labels_file:
        raise FileNotFoundError(f"Labels file not found for version: {version}")
    
    # Download based on format
    if labels_file.endswith(".jsonl"):
        return s3_client.download_jsonl(labels_file)
    elif labels_file.endswith(".csv"):
        return _download_csv(s3_client, labels_file)
    else:
        raise ValueError(f"Unsupported file format: {labels_file}")


def get_latest_label_version(s3_client: S3Client, labels_prefix: str) -> Optional[str]:
    """Get the latest version of labels"""
    files = s3_client.list_files(f"{labels_prefix}/")
    
    versions = []
    for file_path in files:
        if "training_data_" in file_path and "metadata" not in file_path:
            # Extract version from filename: training_data_2025_12_24.jsonl
            parts = file_path.split("/")[-1].replace("training_data_", "").split(".")
            if parts:
                versions.append(parts[0])
    
    if not versions:
        return None
    
    # Sort by date (assuming YYYY_MM_DD format)
    versions.sort(reverse=True)
    return versions[0]


def _download_csv(s3_client: S3Client, s3_path: str) -> List[Dict]:
    """Download labels from CSV"""
    try:
        response = s3_client.client.get_object(
            Bucket=s3_client.bucket,
            Key=s3_path
        )
        csv_data = response['Body'].read().decode('utf-8')
        
        csv_buffer = io.StringIO(csv_data)
        reader = csv.DictReader(csv_buffer)
        return list(reader)
    except Exception as e:
        logger.error(f"Error downloading CSV: {e}")
        return []

