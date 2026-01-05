#!/usr/bin/env python3
"""
Test script to verify CNN integration and all components
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.cnn import (
    test_imports, test_cnn_encoder, test_cnn_architectures,
    test_cnn_models, test_datasets, test_feature_extraction,
    test_training_utilities, test_catboost_cnn_features, test_full_pipeline_simulation
)
from utils.logging_utils import setup_logger

logger = setup_logger("test_cnn", level="INFO")


def main():
    """Run all tests"""
    logger.info("=" * 60)
    logger.info("CNN INTEGRATION TEST SUITE")
    logger.info("=" * 60)
    logger.info("")
    
    tests = [
        ("Imports", test_imports),
        ("CNN Encoder", test_cnn_encoder),
        ("CNN Architectures", test_cnn_architectures),
        ("CNN Models", test_cnn_models),
        ("Datasets", test_datasets),
        ("Feature Extraction", test_feature_extraction),
        ("Training Utilities", test_training_utilities),
        ("CatBoost CNN Features", test_catboost_cnn_features),
        ("Full Pipeline Simulation", test_full_pipeline_simulation),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            logger.error(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
        logger.info("")
    
    logger.info("=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)
    passed = sum(1 for _, result in results if result)
    total = len(results)
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        logger.info(f"{status}: {test_name}")
    
    logger.info("")
    logger.info(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed!")
        return 0
    else:
        logger.error(f"⚠️  {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
