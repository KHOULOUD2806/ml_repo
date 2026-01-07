"""
CNN data preparation - CNN data prep bundled with CNN models
"""
from typing import List, Dict, Tuple, Optional
import numpy as np
from sklearn.model_selection import train_test_split
from data.cnn import build_cnn_data, build_2nx512_data
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("cnn_data_prep", level="INFO")


def prepare_cnn_data_for_training(features: List[Dict], s3_client: S3Client,
                                  test_size: float, random_state: int) -> Optional[Tuple]:
    """Prepare CNN data with train/val/test split"""
    emb_a, emb_b, y_cnn = build_cnn_data(features, s3_client)
    emb_a_train_val, emb_a_test, emb_b_train_val, emb_b_test, y_cnn_train_val, y_cnn_test = \
        train_test_split(emb_a, emb_b, y_cnn, test_size=test_size, random_state=random_state, stratify=y_cnn)
    emb_a_train, emb_a_val, emb_b_train, emb_b_val, y_cnn_train, y_cnn_val = \
        train_test_split(emb_a_train_val, emb_b_train_val, y_cnn_train_val,
                        test_size=0.15, random_state=random_state, stratify=y_cnn_train_val)
    return ((emb_a_train, emb_b_train), (emb_a_val, emb_b_val), (emb_a_test, emb_b_test))


def prepare_2nx512_data_for_training(features: List[Dict], s3_client: S3Client,
                                     test_size: float, random_state: int) -> Optional[Tuple]:
    """Prepare 2Nx512 data with train/val/test split"""
    clip_emb, metadata, similarities, y_cnn = build_2nx512_data(features, s3_client)
    indices = np.arange(len(y_cnn))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=random_state, stratify=y_cnn
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.15, random_state=random_state, stratify=y_cnn[train_val_idx]
    )
    return (
        (clip_emb[train_idx], metadata[train_idx], similarities[train_idx]),
        (clip_emb[val_idx], metadata[val_idx], similarities[val_idx]),
        (clip_emb[test_idx], metadata[test_idx], similarities[test_idx])
    )

