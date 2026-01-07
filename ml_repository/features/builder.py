"""
Feature vector builder - combines metadata and CLIP features
"""
from typing import Dict, Optional
import numpy as np
from features.clip_features import calculate_clip_similarities_hungarian
from data.loader import load_embeddings_from_s3
from utils.s3_utils import S3Client


def build_feature_vector(feat: Dict, s3_client: S3Client, load_embeddings: bool = True) -> Optional[np.ndarray]:
    """Build 28-feature vector for a pair"""
    listing_a_id = feat.get("listing_a_id", "")
    listing_b_id = feat.get("listing_b_id", "")
    if not listing_a_id or not listing_b_id:
        return None
    
    # Load embeddings
    embeddings_a, embeddings_b = None, None
    if load_embeddings:
        embeddings_a = _load_embedding(feat, s3_client, listing_a_id, "embeddings_a_s3_path")
        embeddings_b = _load_embedding(feat, s3_client, listing_b_id, "embeddings_b_s3_path")
    
    # Calculate CLIP similarities
    highest_sim, hungarian_top_k, max_pooling_top_k = \
        calculate_clip_similarities_hungarian(embeddings_a, embeddings_b, top_k=5)
    
    from utils.statics import STANDARD_FEATURE_DIM
    # Build feature vector (STANDARD_FEATURE_DIM features: 17 metadata + 1 highest + 5 hungarian + 5 maxpool)
    metadata_keys = ['price_diff', 'price_ratio', 'sqm_diff', 'sqm_ratio', 'rooms_diff',
                     'same_postal_code', 'same_city', 'same_region', 'same_source',
                     'same_agency', 'same_address', 'price_a', 'price_b',
                     'sqm_a', 'sqm_b', 'rooms_a', 'rooms_b']
    
    feature_vector = [feat.get(k, -1.0 if 'diff' in k or 'ratio' in k or k.endswith('_a') or k.endswith('_b') or k == 'same_agency' else 0) for k in metadata_keys]
    feature_vector.append(highest_sim)
    feature_vector.extend(hungarian_top_k[:5])
    feature_vector.extend(max_pooling_top_k[:5])
    
    return np.array(feature_vector)


def _load_embedding(feat: Dict, s3_client: S3Client, listing_id: str, s3_path_key: str) -> Optional[np.ndarray]:
    """Load embedding from S3 path or listing ID"""
    if s3_path_key in feat:
        return s3_client.download_npy(feat[s3_path_key])
    return load_embeddings_from_s3(s3_client, listing_id)
