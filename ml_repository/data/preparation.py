"""
Data preparation utilities
"""
from typing import List, Dict, Tuple, Optional
import numpy as np
from features.builder import build_feature_vector
from data.loader import load_features_from_s3
from data.split import split_train_val_test
from models.cnn.data_prep import prepare_cnn_data_for_training, prepare_2nx512_data_for_training
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("data_preparation", level="INFO")


def build_feature_vectors(features: List[Dict], s3_client: S3Client) -> Tuple[np.ndarray, np.ndarray]:
    """Build feature vectors from features list"""
    X, y = [], []
    label_map = {"duplicate": 0, "same_house": 1, "none": 2}
    
    for i, feat in enumerate(features):
        if i % 100 == 0:
            logger.info(f"  Processing {i}/{len(features)}...")
        
        feature_vector = build_feature_vector(feat, s3_client, load_embeddings=True)
        if feature_vector is not None:
            X.append(feature_vector)
            label = feat.get("label_numeric", feat.get("label"))
            if isinstance(label, str):
                label = label_map.get(label, -1)
            y.append(label)
    
    logger.info(f"  [OK] {len(X)} samples prepared")
    return np.array(X), np.array(y)


def prepare_training_data(s3_client: S3Client, features_s3_path: str,
                         test_size: float, random_state: int) -> Tuple:
    """Prepare all training data (standard + CNN)"""
    features = load_features_from_s3(s3_client, features_s3_path)
    X, y = build_feature_vectors(features, s3_client)
    X_train, y_train, X_val, y_val, X_test, y_test, label_counts_all = \
        split_train_val_test(X, y, test_size, random_state=random_state)
    return features, X, X_train, y_train, X_val, y_val, X_test, y_test, label_counts_all


def prepare_cnn_data(features, models, s3_client: S3Client,
                     test_size: float, random_state: int) -> Tuple[Optional[Tuple], Optional[Tuple]]:
    """Prepare CNN data for requested models"""
    cnn_data, cnn_2nx512_data = None, None
    if models and "cnn" in models:
        logger.info("Preparing CNN data...")
        cnn_data = prepare_cnn_data_for_training(features, s3_client, test_size, random_state)
    if models and "cnn_2nx512" in models:
        logger.info("Preparing CNN 2xNx512 data...")
        cnn_2nx512_data = prepare_2nx512_data_for_training(features, s3_client, test_size, random_state)
    return cnn_data, cnn_2nx512_data

