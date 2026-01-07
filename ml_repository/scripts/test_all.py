#!/usr/bin/env python3
"""
Test all systems: Labeling and Registry
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logging_utils import setup_logger

logger = setup_logger("test_all", level="INFO")


def main():
    """Run all tests"""
    logger.info("=" * 70)
    logger.info("COMPLETE SYSTEM TEST")
    logger.info("=" * 70)
    
    # Test 1: Labeling
    logger.info("\n" + "=" * 70)
    logger.info("TEST 1: Data Labeling (Merge & Versioning)")
    logger.info("=" * 70)
    try:
        from scripts.test_labeling import test_labeling
        test_labeling()
        logger.info("\n[OK] Labeling test passed")
    except Exception as e:
        logger.error(f"\n[FAIL] Labeling test failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 2: Registry
    logger.info("\n" + "=" * 70)
    logger.info("TEST 2: Model Registry (Registration & Git Hash)")
    logger.info("=" * 70)
    try:
        from scripts.test_registry import test_registry
        test_registry()
        logger.info("\n[OK] Registry test passed")
    except Exception as e:
        logger.error(f"\n[FAIL] Registry test failed: {e}")
        import traceback
        traceback.print_exc()
    
    logger.info("\n" + "=" * 70)
    logger.info("ALL TESTS COMPLETED")
    logger.info("=" * 70)
    logger.info("\nVerify results:")
    logger.info("  1. python -m cli list-labels")
    logger.info("  2. python -m cli list-models")
    logger.info("  3. Check S3: labels/ and registry/")


if __name__ == "__main__":
    main()

