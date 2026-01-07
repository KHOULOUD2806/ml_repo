#!/usr/bin/env python3
"""
Training script 
"""
import argparse
import sys
from pathlib import Path

# Add root directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.pipeline import TrainingPipeline
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("train_s3", level="INFO")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Train ensemble model loading from iDrive S3 and saving to S3"
    )
    
    parser.add_argument(
        "features_s3_path",
        type=str,
        help="S3 path to features file (JSONL or JSON)"
    )
    
    parser.add_argument(
        "--dataset-version",
        type=str,
        default=None,
        help="Dataset version (optional)"
    )
    
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size (default: 0.2)"
    )
    
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state (default: 42)"
    )
    
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["catboost", "xgboost", "ensemble"],
        choices=["catboost", "xgboost", "cnn", "cnn_2nx512", "catboost_cnn_features", "ensemble"],
        help="Models to train: catboost, xgboost, cnn (standalone), cnn_2nx512, catboost_cnn_features (CNN+CatBoost), ensemble"
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    s3_client = S3Client()
    pipeline = TrainingPipeline(s3_client)
    
    # Train
    results = pipeline.train(
        args.features_s3_path,
        models=args.models,
        test_size=args.test_size,
        random_state=args.random_state
    )
    
    logger.info(f"\n[SUCCESS] Training completed!")
    logger.info(f"Run ID: {results['run_id']}")


if __name__ == "__main__":
    main()
