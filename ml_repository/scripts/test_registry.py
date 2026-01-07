#!/usr/bin/env python3
"""
Test script for Model Registry - simulates model registration
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models import ModelRegistry
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("test_registry", level="INFO")


def test_registry():
    """Test model registry registration"""
    logger.info("=" * 60)
    logger.info("Testing Model Registry")
    logger.info("=" * 60)
    
    s3_client = S3Client()
    registry = ModelRegistry(s3_client)
    
    # Create a mock model file path (simulating a trained model)
    # In real scenario, this would be from a training run
    mock_run_path = "deduplication/runs/test_run_20251223T120000Z"
    mock_model_path = f"{mock_run_path}/models/test_model.pkl"
    
    # Simulate metrics from training
    mock_metrics = {
        "accuracy": 0.95,
        "loss": 0.05,
        "f1_score": 0.94,
        "precision": 0.93,
        "recall": 0.95
    }
    
    logger.info("\n[1] Registering test model...")
    logger.info(f"  Model path: {mock_model_path}")
    logger.info(f"  Metrics: {mock_metrics}")
    
    try:
        # Note: This will fail if the model file doesn't exist in S3
        # For testing, we can create a dummy file or skip the actual copy
        # For now, we'll just test the metadata saving part
        
        # Create a dummy model file in S3 for testing
        import pickle
        import io
        dummy_model = {"test": "model"}
        buffer = pickle.dumps(dummy_model)
        
        # Upload dummy model
        s3_client.client.put_object(
            Bucket=s3_client.bucket,
            Key=mock_model_path,
            Body=buffer,
            ContentType='application/octet-stream'
        )
        logger.info(f"  Created dummy model file: {mock_model_path}")
        
        # Register the model
        registry_path = registry.register_model(
            model_type="test-model",
            model_path=mock_model_path,
            metrics=mock_metrics,
            run_id="test_run_20251223T120000Z",
            version=None,  # Auto-increment
            deploy=False
        )
        
        logger.info(f"\n[OK] Model registered successfully!")
        logger.info(f"  Registry path: {registry_path}")
        
        # Verify registration
        logger.info("\n[2] Verifying registration...")
        models = registry.list_models(model_type="test-model")
        
        if models:
            latest = models[0]
            logger.info(f"  Found {len(models)} test-model(s)")
            logger.info(f"  Latest version: {latest.get('version')}")
            logger.info(f"  Git commit: {latest.get('git_commit', 'N/A')}")
            logger.info(f"  Git branch: {latest.get('git_branch', 'N/A')}")
            logger.info(f"  Tags: {latest.get('tags', [])}")
        else:
            logger.warning("  No models found (might need to wait for S3 sync)")
        
        logger.info("\n" + "=" * 60)
        logger.info("Test completed successfully!")
        logger.info("=" * 60)
        logger.info("\nNext steps:")
        logger.info("  1. Check S3: registry/test-model/v1-YYYYMMDD/")
        logger.info("  2. Run: python -m cli list-models --model-type test-model")
        logger.info("  3. Promote: python -m cli promote-model test-model v1-YYYYMMDD")
        
        return True
        
    except Exception as e:
        logger.error(f"\n[FAIL] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_registry()
    sys.exit(0 if success else 1)

