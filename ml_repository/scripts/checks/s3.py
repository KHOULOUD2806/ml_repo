"""
S3 connection verification
"""
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("check_repo", level="INFO")


def check_s3_connection():
    """Check iDrive S3 connection"""
    logger.info("\n" + "=" * 60)
    logger.info("6. iDRIVE S3 CONNECTION VERIFICATION")
    logger.info("=" * 60)
    
    try:
        s3_client = S3Client()
        test_prefix = "deduplication/"
        files = s3_client.list_files(test_prefix)
        
        logger.info(f"  [OK] iDrive S3 connection working")
        logger.info(f"  [OK] {len(files)} files found with prefix '{test_prefix}'")
        
        return {
            "connected": True,
            "files_count": len(files)
        }
    except Exception as e:
        logger.error(f"  [ERROR] iDrive S3 connection error: {e}")
        return {
            "connected": False,
            "error": str(e)
        }

