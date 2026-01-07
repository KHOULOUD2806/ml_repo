"""
CNN data building utilities
"""
from typing import List, Dict
import numpy as np
import torch
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from .processors import process_cnn_feature, process_2nx512_feature

logger = setup_logger("cnn_builders", level="INFO")


def build_cnn_data(features: List[Dict], s3_client: S3Client, max_images: int = 30):
    """Build CNN data for PairFeatureExtractor"""
    embeddings_a_list, embeddings_b_list, y = [], [], []
    label_map = {"duplicate": 0, "same_house": 1, "none": 2}
    for i, feat in enumerate(features):
        if i % 100 == 0:
            logger.info(f"  Processing {i}/{len(features)}...")
        emb_a, emb_b, label = process_cnn_feature(feat, s3_client, max_images, label_map)
        if emb_a is not None:
            embeddings_a_list.append(emb_a)
            embeddings_b_list.append(emb_b)
            y.append(label)
    logger.info(f"  [OK] {len(embeddings_a_list)} CNN samples prepared")
    return (torch.FloatTensor(np.array(embeddings_a_list)),
            torch.FloatTensor(np.array(embeddings_b_list)),
            np.array(y))


def build_2nx512_data(features: List[Dict], s3_client: S3Client, max_images: int = 30):
    """Build 2Nx512 CNN data"""
    clip_embeddings_list, metadata_list, similarities, y = [], [], [], []
    label_map = {"duplicate": 0, "same_house": 1, "none": 2}
    for i, feat in enumerate(features):
        if i % 100 == 0:
            logger.info(f"  Processing {i}/{len(features)}...")
        result = process_2nx512_feature(feat, s3_client, max_images, label_map)
        if result[0] is not None:
            pair_emb, metadata, sim, label = result
            clip_embeddings_list.append(pair_emb)
            metadata_list.append(metadata)
            similarities.append(sim)
            y.append(label)
    logger.info(f"  [OK] {len(clip_embeddings_list)} 2xNx512 samples prepared")
    return (torch.FloatTensor(np.array(clip_embeddings_list)),
            np.array(metadata_list), np.array(similarities), np.array(y))

