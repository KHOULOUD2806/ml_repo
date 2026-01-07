"""
Tests verification
"""
from pathlib import Path
from utils.logging_utils import setup_logger

logger = setup_logger("check_repo", level="INFO")


def check_tests():
    """Check tests"""
    logger.info("\n" + "=" * 60)
    logger.info("5. TESTS VERIFICATION")
    logger.info("=" * 60)
    
    test_files = list(Path("tests").glob("test_*.py"))
    
    if test_files:
        logger.info(f"  [OK] {len(test_files)} test file(s) found:")
        for test_file in test_files:
            logger.info(f"    - {test_file}")
    else:
        logger.warning("  [WARN] No test files found")
    
    return {
        "count": len(test_files),
        "files": [str(f) for f in test_files]
    }

