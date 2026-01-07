"""
CNN utility functions for data preparation
"""
from typing import Optional, Tuple
import numpy as np
from data.loader import load_embeddings_from_s3
from utils.s3_utils import S3Client
from utils.statics import MAX_IMAGES, CLIP_DIM


def _load_all_embeddings(feat: dict, s3_client: S3Client, listing_id: str, s3_path_key: str) -> Optional[np.ndarray]:
    """Load all embeddings for a listing"""
    if s3_path_key in feat:
        embeddings = feat.get(s3_path_key)
        if isinstance(embeddings, list):
            return np.array(embeddings, dtype=np.float32)
        return s3_client.download_npy(embeddings)
    embeddings = load_embeddings_from_s3(s3_client, listing_id)
    if embeddings is not None and isinstance(embeddings, np.ndarray):
        return embeddings
    return None


def _pad_or_truncate(embeddings: Optional[np.ndarray], max_images: int) -> np.ndarray:
    """Pad or truncate embeddings to max_images"""
    if embeddings is None or len(embeddings) == 0:
        return np.zeros((max_images, CLIP_DIM), dtype=np.float32)
    if len(embeddings) > max_images:
        return embeddings[:max_images]
    padding = np.zeros((max_images - len(embeddings), CLIP_DIM), dtype=np.float32)
    return np.vstack([embeddings, padding])


def prepare_cnn_embeddings(feat: dict, s3_client: S3Client, max_images: int = MAX_IMAGES) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Prepare embeddings for CNN: returns (embeddings_a, embeddings_b) as arrays"""
    listing_a_id = feat.get("listing_a_id", "")
    listing_b_id = feat.get("listing_b_id", "")
    if not listing_a_id or not listing_b_id:
        return None, None
    embeddings_a = _load_all_embeddings(feat, s3_client, listing_a_id, "embeddings_a_s3_path")
    embeddings_b = _load_all_embeddings(feat, s3_client, listing_b_id, "embeddings_b_s3_path")
    embeddings_a = _pad_or_truncate(embeddings_a, max_images)
    embeddings_b = _pad_or_truncate(embeddings_b, max_images)
    return embeddings_a, embeddings_b


def prepare_2nx512_embeddings(feat: dict, s3_client: S3Client, max_images: int = MAX_IMAGES) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Prepare embeddings for 2xNx512 architecture"""
    return prepare_cnn_embeddings(feat, s3_client, max_images)

