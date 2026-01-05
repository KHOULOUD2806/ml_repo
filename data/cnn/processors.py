"""
CNN feature and data processing utilities
"""
from typing import Dict, Tuple, Optional
import numpy as np
from features.builder import build_feature_vector
from features.clip_features import calculate_clip_similarities_hungarian
from utils.s3_utils import S3Client


def process_cnn_feature(feat: Dict, s3_client: S3Client, max_images: int, label_map: dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[int]]:
    """Process single feature for CNN data"""
    from features.cnn.cnn_utils import prepare_cnn_embeddings
    emb_a, emb_b = prepare_cnn_embeddings(feat, s3_client, max_images)
    if emb_a is None or emb_b is None:
        return None, None, None
    label = feat.get("label_numeric", feat.get("label"))
    if isinstance(label, str):
        label = label_map.get(label, -1)
    return emb_a, emb_b, label


def process_2nx512_feature(feat: Dict, s3_client: S3Client, max_images: int, label_map: dict):
    """Process single feature for 2Nx512 architecture"""
    from features.cnn.cnn_utils import prepare_2nx512_embeddings
    emb_a, emb_b = prepare_2nx512_embeddings(feat, s3_client, max_images)
    if emb_a is None or emb_b is None:
        return None, None, None, None, None
    pair_embeddings = np.stack([emb_a, emb_b], axis=0)
    metadata = build_feature_vector(feat, s3_client)
    emb_a_list = [emb_a] if len(emb_a.shape) == 1 else emb_a.tolist()
    emb_b_list = [emb_b] if len(emb_b.shape) == 1 else emb_b.tolist()
    highest_sim, _, _ = calculate_clip_similarities_hungarian(emb_a_list, emb_b_list, top_k=5)
    label = feat.get("label_numeric", feat.get("label"))
    if isinstance(label, str):
        label = label_map.get(label, -1)
    return pair_embeddings, metadata, highest_sim, label

