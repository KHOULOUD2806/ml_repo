"""
Upload operations for labeling system
"""
from typing import List, Dict, Optional
from datetime import datetime
import io
import csv
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("labeling_upload", level="INFO")


def upload_labels_to_s3(s3_client: S3Client, labels_prefix: str, labels: List[Dict],
                        version: Optional[str] = None, format: str = "jsonl") -> str:
    """
    Upload labeled pairs to S3 with versioning
    
    Args:
        s3_client: S3 client instance
        labels_prefix: S3 prefix for labels
        labels: List of labeled pairs
        version: Optional version string. If None, uses timestamp
        format: 'jsonl' or 'csv'
    
    Returns:
        S3 path to uploaded labels file
    """
    if version is None:
        version = datetime.now().strftime("%Y_%m_%d")
    
    filename = f"training_data_{version}.{format}"
    labels_path = f"{labels_prefix}/{filename}"
    
    logger.info(f"Uploading {len(labels)} labeled pairs to {labels_path}")
    
    if format == "jsonl":
        success = s3_client.upload_jsonl(labels, labels_path)
    elif format == "csv":
        success = _upload_csv(s3_client, labels, labels_path)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    if not success:
        raise RuntimeError(f"Failed to upload labels to {labels_path}")
    
    # Save metadata
    metadata_path = f"{labels_prefix}/metadata_{version}.json"
    metadata = {
        "version": version,
        "filename": filename,
        "labels_path": labels_path,
        "num_pairs": len(labels),
        "format": format,
        "uploaded_at": datetime.now().isoformat()
    }
    
    s3_client.upload_json(metadata, metadata_path)
    
    logger.info(f"Labels uploaded successfully: {labels_path}")
    return labels_path


def _upload_csv(s3_client: S3Client, labels: List[Dict], s3_path: str) -> bool:
    """Upload labels as CSV"""
    if not labels:
        return False
    
    # Get all unique keys from labels
    fieldnames = set()
    for label in labels:
        fieldnames.update(label.keys())
    fieldnames = sorted(list(fieldnames))
    
    # Create CSV in memory
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(labels)
    
    # Upload to S3
    csv_data = csv_buffer.getvalue().encode('utf-8')
    try:
        s3_client.client.put_object(
            Bucket=s3_client.bucket,
            Key=s3_path,
            Body=csv_data,
            ContentType='text/csv'
        )
        return True
    except Exception as e:
        logger.error(f"Error uploading CSV: {e}")
        return False

