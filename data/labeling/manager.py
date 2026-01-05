"""
Label Manager - Main class for managing labeled training pairs
"""
from typing import List, Dict, Optional
from datetime import datetime
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from data.labeling.upload import upload_labels_to_s3
from data.labeling.download import download_labels_from_s3, get_latest_label_version
from data.labeling.queries import list_label_versions

logger = setup_logger("labeling", level="INFO")


class LabelManager:
    """Manages labeled training pairs with versioning"""
    
    def __init__(self, s3_client: S3Client, labels_prefix: str = "labels"):
        self.s3_client = s3_client
        self.labels_prefix = labels_prefix
    
    def upload_labels(self, labels: List[Dict], version: Optional[str] = None,
                     format: str = "jsonl") -> str:
        """
        Upload labeled pairs to S3 with versioning
        
        Args:
            labels: List of labeled pairs, each with keys like:
                   {'id_a': str, 'id_b': str, 'label': int/str}
            version: Optional version string. If None, uses timestamp
            format: 'jsonl' or 'csv'
        
        Returns:
            S3 path to uploaded labels file
        """
        return upload_labels_to_s3(self.s3_client, self.labels_prefix, labels, version, format)
    
    def download_labels(self, version: Optional[str] = None,
                      latest: bool = True) -> List[Dict]:
        """
        Download labeled pairs from S3
        
        Args:
            version: Specific version to download. If None and latest=True, gets latest
            latest: If True and version=None, gets the latest version
        
        Returns:
            List of labeled pairs
        """
        if version is None and latest:
            version = get_latest_label_version(self.s3_client, self.labels_prefix)
        
        if version is None:
            raise ValueError("No version specified and no versions found")
        
        return download_labels_from_s3(self.s3_client, self.labels_prefix, version)
    
    def list_versions(self) -> List[Dict]:
        """List all available label versions"""
        return list_label_versions(self.s3_client, self.labels_prefix)
    
    def add_labels(self, new_labels: List[Dict], merge_with_version: Optional[str] = None,
                   new_version: Optional[str] = None) -> str:
        """
        Add new labels to Gold dataset, creating new version (e.g., v1 -> v1.1, v1.1 -> v1.2)
        
        Workflow:
        1. Download existing Gold dataset (via download.py)
        2. Merge new labels with existing (via merge.py)
        3. Upload merged dataset as new version (via upload.py)
        
        Args:
            new_labels: New labeled pairs to add
            merge_with_version: Gold dataset version to merge with (e.g., "v1", "v1.1")
            new_version: Optional version name. If None, auto-increments from merge_with_version
        
        Returns:
            S3 path to uploaded labels
        """
        from data.labeling.merge import merge_labels
        
        if merge_with_version:
            # Download existing Gold dataset
            existing_labels = self.download_labels(version=merge_with_version, latest=False)
            # Merge with new labels (creates new version automatically)
            labels_to_upload, auto_version = merge_labels(existing_labels, new_labels, merge_with_version)
            # Use auto-generated version if not specified
            if new_version is None:
                new_version = auto_version
        else:
            labels_to_upload = new_labels
        
        return self.upload_labels(labels_to_upload, version=new_version)

