"""
Storage operations for model registry
"""
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("registry_storage", level="INFO")


def copy_model_file(s3_client: S3Client, source_path: str, dest_path: str) -> bool:
    """Copy model file from source to destination in S3"""
    try:
        # Download from source
        response = s3_client.client.get_object(
            Bucket=s3_client.bucket,
            Key=source_path
        )
        model_data = response['Body'].read()
        
        # Upload to destination
        s3_client.client.put_object(
            Bucket=s3_client.bucket,
            Key=dest_path,
            Body=model_data,
            ContentType='application/octet-stream'
        )
        return True
    except Exception as e:
        logger.error(f"Error copying model file: {e}")
        return False

