"""
Version management for model registry
"""
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from utils.statics import MIN_PATH_PARTS_FOR_VERSION, FIRST_VERSION_NUMBER

logger = setup_logger("registry_versioning", level="INFO")


def get_next_version(s3_client: S3Client, registry_prefix: str, 
                     model_type: str, deploy: bool) -> str:
    """Get next version number for a model type"""
    model_prefix = f"{registry_prefix}/{model_type}/"
    existing_files = s3_client.list_files(model_prefix)
    
    # Extract existing versions
    versions = []
    for file_path in existing_files:
        # Format: registry/<model_type>/v<version>-<date>/...
        parts = file_path.split("/")
        if len(parts) >= MIN_PATH_PARTS_FOR_VERSION:
            version_part = parts[2]
            if version_part.startswith("v"):
                # Extract version number (e.g., "v1-20251223" -> 1)
                try:
                    version_num = int(version_part.split("-")[0][1:])
                    versions.append(version_num)
                except ValueError:
                    pass
    
    if not versions:
        return FIRST_VERSION_NUMBER
    
    return str(max(versions) + 1)

