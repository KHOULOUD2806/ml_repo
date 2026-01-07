"""
Data loading utilities from S3
"""
from typing import List, Dict, Optional
import numpy as np
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("data_loader", level="INFO")


def load_features_from_s3(s3_client: S3Client, features_path: str) -> List[Dict]:
    """Load features from S3 (JSONL or JSON format)"""
    logger.info(f"Loading features from S3: {features_path}")
    
    if features_path.endswith('.jsonl'):
        features = s3_client.download_jsonl(features_path)
    else:
        data = s3_client.download_json(features_path)
        if data and "features" in data:
            features = data["features"]
        elif data and isinstance(data, list):
            features = data
        else:
            raise ValueError(f"Invalid features format in {features_path}")
    
    logger.info(f"  Loaded {len(features)} features")
    return features


def load_embeddings_from_s3(
    s3_client: S3Client,
    listing_id: str,
    s3_prefix: str = "deduplication/listings"
) -> Optional[np.ndarray]:
    """Load CLIP embeddings for a listing from S3"""
    listing_prefix = f"{s3_prefix}/{listing_id}/"
    files = s3_client.list_files(listing_prefix)
    
    data_dirs = [f for f in files if "/data_" in f and "/clip_embeddings.npy" in f]
    if not data_dirs:
        return None
    
    latest = sorted(data_dirs)[-1]
    return s3_client.download_npy(latest)

