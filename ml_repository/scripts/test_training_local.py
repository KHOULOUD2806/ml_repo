#!/usr/bin/env python3
"""
Test training locally with a small sample before running on Sky Pilot
"""
import sys
import os
from pathlib import Path

# Add root directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from training.pipeline import TrainingPipeline

logger = setup_logger("test_training", level="INFO")


def test_training_local(features_s3_path: str, sample_size: int = 50):
    """
    Test training locally with a small sample
    
    Args:
        features_s3_path: S3 path to features file
        sample_size: Number of samples to use for testing
    """
    logger.info("=" * 60)
    logger.info("Local Training Test")
    logger.info("=" * 60)
    
    # Check S3 connection
    logger.info("\n[1] Testing S3 connection...")
    s3_client = S3Client()
    try:
        # Try to list files
        test_files = s3_client.list_files("deduplication/")
        logger.info(f"  S3 connection OK ({len(test_files)} files found)")
    except Exception as e:
        logger.error(f"  S3 connection failed: {e}")
        logger.info("  Make sure your .env file has correct credentials")
        return False
    
    # Check if features file exists
    logger.info(f"\n[2] Checking features file: {features_s3_path}")
    if not s3_client.exists(features_s3_path):
        logger.error(f"  Features file not found: {features_s3_path}")
        logger.info("  Create a sample with: python scripts/create_sample_dataset.py <source_path>")
        return False
    logger.info("  Features file exists")
    
    # Load a small sample to verify
    logger.info(f"\n[3] Loading sample ({sample_size} samples)...")
    from data.loader import load_features_from_s3
    try:
        all_features = load_features_from_s3(s3_client, features_s3_path)
        logger.info(f"  Total features in file: {len(all_features)}")
        
        if len(all_features) < sample_size:
            logger.warning(f"  File has only {len(all_features)} samples, using all")
        else:
            logger.info(f"  File has enough samples for testing")
    except Exception as e:
        logger.error(f"  Failed to load features: {e}")
        return False
    
    # Test pipeline initialization
    logger.info(f"\n[4] Testing TrainingPipeline initialization...")
    try:
        pipeline = TrainingPipeline(s3_client)
        logger.info("  TrainingPipeline initialized")
    except Exception as e:
        logger.error(f"  Failed to initialize pipeline: {e}")
        return False
    
    logger.info("\n" + "=" * 60)
    logger.info("All checks passed! Ready for Sky Pilot")
    logger.info("=" * 60)
    logger.info(f"\nNext steps:")
    logger.info(f"  1. Create sample: python scripts/create_sample_dataset.py {features_s3_path} --sample-size 100")
    logger.info(f"  2. Set FEATURES_S3_PATH to the sample path")
    logger.info(f"  3. Launch: FEATURES_S3_PATH=<sample_path> sky launch sky_train_sample.yaml")
    
    return True


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Test training setup locally before running on Sky Pilot"
    )
    
    parser.add_argument(
        "features_s3_path",
        type=str,
        help="S3 path to features file (or sample dataset)"
    )
    
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50,
        help="Sample size to test with (default: 50)"
    )
    
    args = parser.parse_args()
    
    success = test_training_local(args.features_s3_path, args.sample_size)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

