"""
S3 validation tests
"""
from utils.logging_utils import setup_logger
from utils.s3_utils import S3Client

logger = setup_logger("validate_repo", level="INFO")


def test_s3_client():
    """Test S3Client initialization"""
    logger.info("=" * 60)
    logger.info("Testing S3Client...")
    logger.info("=" * 60)
    
    try:
        s3_client = S3Client()
        assert s3_client.bucket is not None
        assert s3_client.client is not None
        logger.info("✅ S3Client initialization")
        return True, []
    except Exception as e:
        logger.error(f"❌ S3Client test failed: {e}")
        return False, [str(e)]

