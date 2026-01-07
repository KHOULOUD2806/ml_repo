#!/usr/bin/env python3
"""
Create a small sample dataset from S3 for testing
"""
import sys
import json
import random
from pathlib import Path
from typing import List, Dict
from datetime import datetime

# Add root directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("create_sample", level="INFO")


def create_sample_dataset(
    source_features_path: str,
    sample_size: int = 100,
    output_path: str = None,
    random_seed: int = 42
) -> str:
    """
    Create a small sample dataset from S3 features file
    
    Args:
        source_features_path: S3 path to full features file
        sample_size: Number of samples to include
        output_path: S3 path for output (auto-generated if None)
        random_seed: Random seed for sampling
    
    Returns:
        S3 path to created sample dataset
    """
    logger.info("=" * 60)
    logger.info("Creating Sample Dataset")
    logger.info("=" * 60)
    
    s3_client = S3Client()
    
    # Load full dataset
    logger.info(f"\n[1] Loading features from: {source_features_path}")
    from data.loader import load_features_from_s3
    all_features = load_features_from_s3(s3_client, source_features_path)
    
    if not all_features:
        raise ValueError(f"No features found at {source_features_path}")
    
    logger.info(f"  Total features: {len(all_features)}")
    
    # Sample randomly
    logger.info(f"\n[2] Sampling {sample_size} features...")
    random.seed(random_seed)
    sampled_features = random.sample(all_features, min(sample_size, len(all_features)))
    
    logger.info(f"  Sampled: {len(sampled_features)} features")
    
    # Count labels
    label_counts = {}
    for feat in sampled_features:
        label = feat.get("label_numeric", feat.get("label", "unknown"))
        if isinstance(label, str):
            label_map = {"duplicate": 0, "same_house": 1, "none": 2}
            label = label_map.get(label, label)
        label_counts[label] = label_counts.get(label, 0) + 1
    
    logger.info(f"  Label distribution: {label_counts}")
    
    # Generate output path
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
        output_path = f"deduplication/datasets/sample_{timestamp}/features.jsonl"
    
    # Save to S3
    logger.info(f"\n[3] Saving sample to: {output_path}")
    
    # Upload as JSONL
    if s3_client.upload_jsonl(sampled_features, output_path):
        logger.info(f"  [OK] Sample dataset saved")
    else:
        raise RuntimeError(f"Failed to save sample dataset to {output_path}")
    
    logger.info(f"\n[SUCCESS] Sample dataset created!")
    logger.info(f"  Path: {output_path}")
    logger.info(f"  Size: {len(sampled_features)} samples")
    
    return output_path


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Create a small sample dataset from S3 for testing"
    )
    
    parser.add_argument(
        "source_features_path",
        type=str,
        help="S3 path to full features file"
    )
    
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100,
        help="Number of samples to include (default: 100)"
    )
    
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="S3 output path (default: auto-generated)"
    )
    
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42)"
    )
    
    args = parser.parse_args()
    
    try:
        output_path = create_sample_dataset(
            args.source_features_path,
            args.sample_size,
            args.output_path,
            args.random_seed
        )
        
        logger.info(f"\nSample dataset created: {output_path}")
        logger.info(f"\nTo use with Sky Pilot, set FEATURES_S3_PATH environment variable:")
        logger.info(f"  export FEATURES_S3_PATH={output_path}")
        
    except Exception as e:
        logger.error(f"[ERROR] Failed to create sample: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

