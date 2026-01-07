"""
Query operations for labeling system
"""
from typing import List, Dict
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("labeling_queries", level="INFO")


def list_label_versions(s3_client: S3Client, labels_prefix: str) -> List[Dict]:
    """List all available label versions"""
    files = s3_client.list_files(f"{labels_prefix}/")
    
    versions = {}
    for file_path in files:
        if "metadata_" in file_path:
            try:
                metadata = s3_client.download_json(file_path)
                version = metadata.get("version")
                if version:
                    versions[version] = metadata
            except Exception as e:
                logger.warning(f"Failed to load metadata from {file_path}: {e}")
    
    # Sort by uploaded_at (most recent first)
    version_list = list(versions.values())
    version_list.sort(key=lambda x: x.get("uploaded_at", ""), reverse=True)
    return version_list

