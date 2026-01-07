#!/usr/bin/env python3
"""
Data processing script to prepare training data from S3
- Loads features from S3
- Processes embeddings
- Splits into train/test/val
- Saves processed data to S3
"""
import sys
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split

# Add root directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from scripts.train_with_s3 import (
    load_features_from_s3,
    build_feature_vector,
    calculate_clip_similarities_hungarian
)


def process_features_for_training(
    features_s3_path: str,
    output_s3_path: str,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
    logger=None
) -> Dict:
    """
    Process features for training: load, build vectors, split, save to S3
    
    Returns:
        Dict with paths to processed data in S3
    """
    if logger is None:
        logger = setup_logger("process_data", level="INFO")
    logger.info("=" * 60)
    logger.info("Data Processing for Training")
    logger.info("=" * 60)
    
    s3_client = S3Client()
    
    # Load features from S3
    logger.info(f"\n[1] Loading features from S3: {features_s3_path}")
    features = load_features_from_s3(s3_client, features_s3_path)
    
    if not features:
        raise ValueError("No features loaded from S3")
    
    logger.info(f"  [OK] {len(features)} features loaded")
    
    # Build feature vectors
    logger.info("\n[2] Building feature vectors...")
    X = []
    y = []
    pair_ids = []
    
    for i, feat in enumerate(features):
        if i % 100 == 0:
            logger.info(f"  Processing {i}/{len(features)}...")
        
        feature_vector = build_feature_vector(feat, s3_client, load_embeddings=True)
        if feature_vector is not None:
            X.append(feature_vector)
            label = feat.get("label_numeric", feat.get("label"))
            if isinstance(label, str):
                label_map = {"duplicate": 0, "same_house": 1, "none": 2}
                label = label_map.get(label, -1)
            y.append(label)
            pair_ids.append(feat.get("pair_id", f"pair_{i}"))
    
    X = np.array(X)
    y = np.array(y)
    
    logger.info(f"  [OK] {len(X)} samples prepared")
    logger.info(f"  Feature dimension: {X.shape[1]}")
    
    # Train/test split
    logger.info(f"\n[3] Train/test split (test_size={test_size})...")
    X_train, X_test, y_train, y_test, train_ids, test_ids = train_test_split(
        X, y, pair_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    logger.info(f"  Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Train/val split
    logger.info(f"\n[4] Train/val split (val_size={val_size})...")
    X_train_final, X_val, y_train_final, y_val, train_ids_final, val_ids = train_test_split(
        X_train, y_train, train_ids,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train
    )
    logger.info(f"  Train: {len(X_train_final)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Save to S3
    logger.info(f"\n[5] Saving processed data to S3: {output_s3_path}")
    
    # Save numpy arrays
    data_paths = {}
    for split_name, data, labels, ids in [
        ("train", X_train_final, y_train_final, train_ids_final),
        ("val", X_val, y_val, val_ids),
        ("test", X_test, y_test, test_ids)
    ]:
        # Save features
        from utils.statics import S3_PATH_DATA
        X_path = f"{output_s3_path}/{S3_PATH_DATA}/X_{split_name}.npy"
        y_path = f"{output_s3_path}/{S3_PATH_DATA}/y_{split_name}.npy"
        ids_path = f"{output_s3_path}/{S3_PATH_DATA}/{split_name}_ids.jsonl"
        
        if s3_client.upload_npy(data, X_path) and \
           s3_client.upload_npy(labels, y_path) and \
           s3_client.upload_jsonl([{"pair_id": pid} for pid in ids], ids_path):
            logger.info(f"  [OK] {split_name} data saved")
            data_paths[split_name] = {
                "X": X_path,
                "y": y_path,
                "ids": ids_path
            }
        else:
            logger.error(f"  [ERROR] Failed to save {split_name} data")
    
    # Save metadata
    metadata = {
        "created_at": datetime.now().isoformat(),
        "source_features": features_s3_path,
        "total_samples": len(X),
        "feature_dim": X.shape[1],
        "train_samples": len(X_train_final),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "test_size": test_size,
        "val_size": val_size,
        "random_state": random_state,
        "data_paths": data_paths
    }
    
    metadata_path = f"{output_s3_path}/metadata.json"
    if s3_client.upload_json(metadata, metadata_path):
        logger.info(f"  [OK] Metadata saved")
    
    logger.info("\n" + "=" * 60)
    logger.info("Data processing completed!")
    logger.info("=" * 60)
    logger.info(f"Output path: {output_s3_path}")
    
    return {
        "output_path": output_s3_path,
        "metadata": metadata,
        "data_paths": data_paths
    }


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Process data for training (load from S3, split, save to S3)"
    )
    
    parser.add_argument(
        "features_s3_path",
        type=str,
        help="S3 path to features file"
    )
    
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="S3 output path (default: auto-generated)"
    )
    
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size (default: 0.2)"
    )
    
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
        help="Validation set size (default: 0.15)"
    )
    
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state (default: 42)"
    )
    
    args = parser.parse_args()
    
    # Initialize logger after argparse
    logger = setup_logger("process_data", level="INFO")
    
    # Generate output path if not provided
    if args.output_path is None:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
        args.output_path = f"deduplication/runs/run_{timestamp}/data"
    
    # Process
    results = process_features_for_training(
        args.features_s3_path,
        args.output_path,
        args.test_size,
        args.val_size,
        args.random_state,
        logger
    )
    
    logger.info(f"\n[SUCCESS] Data processing completed!")
    logger.info(f"Output: {results['output_path']}")


if __name__ == "__main__":
    main()

