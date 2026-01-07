#!/usr/bin/env python3
"""
Complete repository validation script - orchestrates all validation tests
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logging_utils import setup_logger
from tests.validators import (
    test_imports, test_model_initialization, test_base_model_interface,
    test_feature_extraction, test_data_operations, test_evaluation,
    test_s3_client, test_pipeline_initialization, test_file_structure,
    test_syntax_errors
)

logger = setup_logger("validate_repo", level="INFO")


def main():
    """Run all validation tests"""
    logger.info("=" * 60)
    logger.info("ML REPOSITORY - COMPLETE VALIDATION")
    logger.info("=" * 60)
    logger.info("")
    
    tests = [
        ("File Structure", test_file_structure),
        ("Syntax Errors", test_syntax_errors),
        ("Imports", test_imports),
        ("Model Initialization", test_model_initialization),
        ("BaseModel Interface", test_base_model_interface),
        ("Feature Extraction", test_feature_extraction),
        ("Data Operations", test_data_operations),
        ("Evaluation", test_evaluation),
        ("S3Client", test_s3_client),
        ("TrainingPipeline", test_pipeline_initialization),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            success, errors = test_func()
            results.append((test_name, success, errors))
            logger.info("")
        except Exception as e:
            logger.error(f"❌ {test_name} failed with exception: {e}")
            logger.error(traceback.format_exc())
            results.append((test_name, False, [str(e)]))
            logger.info("")
    
    # Final summary
    logger.info("=" * 60)
    logger.info("VALIDATION SUMMARY")
    logger.info("=" * 60)
    
    passed = sum(1 for _, success, _ in results if success)
    total = len(results)
    
    for test_name, success, errors in results:
        status = "✅ PASS" if success else "❌ FAIL"
        logger.info(f"{status}: {test_name}")
        if errors:
            for error in errors[:3]:
                logger.info(f"    - {error}")
    
    logger.info("")
    logger.info(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 Repository validation PASSED - Ready to send!")
        return 0
    else:
        logger.error(f"⚠️  {total - passed} test(s) failed - Fix issues before sending")
        return 1


if __name__ == "__main__":
    sys.exit(main())
