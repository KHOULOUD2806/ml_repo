"""
Pipeline validation tests
"""
from utils.logging_utils import setup_logger
from utils.s3_utils import S3Client
from training.pipeline import TrainingPipeline

logger = setup_logger("validate_repo", level="INFO")


def test_pipeline_initialization():
    """Test TrainingPipeline initialization"""
    logger.info("=" * 60)
    logger.info("Testing TrainingPipeline...")
    logger.info("=" * 60)
    
    try:
        s3_client = S3Client()
        pipeline = TrainingPipeline(s3_client)
        assert pipeline.s3_client is not None
        assert pipeline.run_manager is not None
        logger.info("✅ TrainingPipeline initialization")
        return True, []
    except Exception as e:
        logger.error(f"❌ TrainingPipeline test failed: {e}")
        return False, [str(e)]

