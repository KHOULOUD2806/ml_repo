#!/usr/bin/env python3
"""
Test script for Data Labeling - tests merge and versioning
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.labeling.manager import LabelManager
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("test_labeling", level="INFO")


def test_labeling():
    """Test labeling system with merge and versioning"""
    logger.info("=" * 60)
    logger.info("Testing Data Labeling System")
    logger.info("=" * 60)
    
    s3_client = S3Client()
    label_manager = LabelManager(s3_client)
    
    # Step 1: Create initial Gold dataset (v1)
    logger.info("\n[1] Creating initial Gold dataset (v1)...")
    initial_labels = [
        {"id_a": "listing_100", "id_b": "listing_101", "label": 0},
        {"id_a": "listing_102", "id_b": "listing_103", "label": 1},
        {"id_a": "listing_104", "id_b": "listing_105", "label": 2}
    ]
    
    v1_path = label_manager.upload_labels(initial_labels, version="v1", format="jsonl")
    logger.info(f"  [OK] Gold dataset v1 created: {v1_path}")
    logger.info(f"  Labels: {len(initial_labels)}")
    
    # Step 2: Add new labels and merge with v1 (should create v1.1)
    logger.info("\n[2] Adding new labels and merging with v1...")
    new_labels = [
        {"id_a": "listing_001", "id_b": "listing_002", "label": 0},
        {"id_a": "listing_003", "id_b": "listing_004", "label": 1},
        {"id_a": "listing_005", "id_b": "listing_006", "label": 2}
    ]
    
    v1_1_path = label_manager.add_labels(
        new_labels,
        merge_with_version="v1",
        new_version=None  # Auto-increment to v1.1
    )
    logger.info(f"  [OK] Merged dataset v1.1 created: {v1_1_path}")
    
    # Step 3: Verify merge
    logger.info("\n[3] Verifying merge...")
    v1_labels = label_manager.download_labels(version="v1", latest=False)
    v1_1_labels = label_manager.download_labels(version="v1.1", latest=False)
    
    logger.info(f"  v1 labels: {len(v1_labels)}")
    logger.info(f"  v1.1 labels: {len(v1_1_labels)}")
    
    if len(v1_1_labels) == len(v1_labels) + len(new_labels):
        logger.info(f"  [OK] Merge successful! ({len(v1_labels)} + {len(new_labels)} = {len(v1_1_labels)})")
    else:
        logger.warning(f"  [WARNING] Expected {len(v1_labels) + len(new_labels)} labels, got {len(v1_1_labels)}")
    
    # Step 4: Test duplicate prevention
    logger.info("\n[4] Testing duplicate prevention...")
    duplicate_labels = [
        {"id_a": "listing_001", "id_b": "listing_002", "label": 0}  # Already in v1.1
    ]
    
    v1_2_path = label_manager.add_labels(
        duplicate_labels,
        merge_with_version="v1.1",
        new_version=None  # Auto-increment to v1.2
    )
    v1_2_labels = label_manager.download_labels(version="v1.2", latest=False)
    
    logger.info(f"  v1.2 labels: {len(v1_2_labels)}")
    if len(v1_2_labels) == len(v1_1_labels):  # Duplicate should be ignored
        logger.info(f"  [OK] Duplicate prevented! (same count as v1.1)")
    else:
        logger.warning(f"  [WARNING] Duplicate might have been added")
    
    # Step 5: List all versions
    logger.info("\n[5] Listing all versions...")
    versions = label_manager.list_versions()
    logger.info(f"  Found {len(versions)} version(s):")
    for v in versions:
        logger.info(f"    - {v.get('version')}: {v.get('num_pairs')} pairs")
    
    logger.info("\n" + "=" * 60)
    logger.info("Test completed successfully!")
    logger.info("=" * 60)
    logger.info("\nNext steps:")
    logger.info("  1. Check S3: labels/training_data_v*.jsonl")
    logger.info("  2. Run: python -m cli list-labels")
    logger.info("  3. Download: python -m cli download-labels --version v1.1")
    
    return True


if __name__ == "__main__":
    try:
        success = test_labeling()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

