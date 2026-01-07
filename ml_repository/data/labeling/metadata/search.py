"""
Metadata search and loading utilities
"""
import sys
import json
from pathlib import Path
from typing import Dict
from utils.s3_utils import S3Client


def load_listing_metadata(listing_id: str, s3_client: S3Client) -> Dict:
    """
    Load listing metadata from local filesystem and S3
    
    Args:
        listing_id: Listing ID
        s3_client: S3 client instance
    
    Returns:
        Dict with listing metadata
    """
    workspace_root = Path(__file__).parent.parent.parent.parent.parent
    sources = ['immowelt', 'kleinanzeigen']
    
    # Method 0: Search in local filesystem (HIGHEST PRIORITY)
    for source in sources:
        possible_paths = [
            workspace_root / "real_estate_records" / "scraped_data_structured_2" / source / f"{listing_id}.json",
            Path("real_estate_records") / "scraped_data_structured_2" / source / f"{listing_id}.json",
            Path("/workspace/real_estate_records") / "scraped_data_structured_2" / source / f"{listing_id}.json",
        ]
        
        for local_path in possible_paths:
            if local_path.exists() and local_path.is_file():
                try:
                    with open(local_path, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                        if metadata and isinstance(metadata, dict) and len(metadata) > 0:
                            sys.stderr.write(f"      ✓ Metadata found (structured): {local_path}\n")
                            return metadata
                except Exception as e:
                    continue
    
    # Search in scraped_data_json_2 (original format)
    for source in sources:
        possible_paths = [
            workspace_root / "real_estate_records" / "scraped_data_json_2" / source / f"{listing_id}.json",
            Path("real_estate_records") / "scraped_data_json_2" / source / f"{listing_id}.json",
            Path("/workspace/real_estate_records") / "scraped_data_json_2" / source / f"{listing_id}.json",
        ]
        
        for local_path in possible_paths:
            if local_path.exists() and local_path.is_file():
                try:
                    with open(local_path, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                        if metadata and isinstance(metadata, dict) and len(metadata) > 0:
                            sys.stderr.write(f"      ✓ Metadata found (json): {local_path}\n")
                            return metadata
                except Exception as e:
                    continue
    
    # If not found locally, search in S3
    try:
        # Method 1: Search in real_estate_records
        prefixes_to_try = [
            f"real_estate_records/{listing_id}.json",
            f"real_estate_records/{listing_id}/metadata.json",
            f"real_estate_records/listings/{listing_id}.json",
        ]
        
        for prefix in prefixes_to_try:
            if s3_client.exists(prefix):
                try:
                    metadata = s3_client.download_json(prefix)
                    if metadata:
                        return metadata
                except Exception as e:
                    continue
        
        # Search in all files in real_estate_records
        base_prefix = "real_estate_records/"
        try:
            subdirs = ["", "listings/", f"{listing_id}/", "data/", "metadata/", "records/"]
            for subdir in subdirs:
                prefix = f"{base_prefix}{subdir}"
                try:
                    files = s3_client.list_files(prefix, max_keys=1000)
                    for file_path in files:
                        if listing_id in file_path and file_path.endswith('.json'):
                            try:
                                metadata = s3_client.download_json(file_path)
                                if metadata and isinstance(metadata, dict) and len(metadata) > 0:
                                    if (listing_id in str(metadata.get('listing_id', '')) or 
                                        listing_id in str(metadata.get('id', '')) or
                                        listing_id in file_path):
                                        sys.stderr.write(f"      ✓ Metadata found in: {file_path}\n")
                                        return metadata
                            except Exception as e:
                                continue
                except Exception as e:
                    continue
        except Exception as e:
            pass
    except Exception as e:
        pass
    
    return {}

