"""
Query operations for model registry
"""
from typing import Dict, Optional, List
from datetime import datetime
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from utils.statics import MIN_PATH_PARTS_FOR_VERSION

logger = setup_logger("registry_queries", level="INFO")


def list_registered_models(s3_client: S3Client, registry_prefix: str,
                          model_type: Optional[str] = None) -> List[Dict]:
    """List all registered models"""
    prefix = f"{registry_prefix}/"
    if model_type:
        prefix = f"{registry_prefix}/{model_type}/"
    
    files = s3_client.list_files(prefix)
    
    # Extract unique model versions
    models = {}
    for file_path in files:
        # Format: registry/<model_type>/v<version>-<date>/metadata.json
        if file_path.endswith("/metadata.json"):
            parts = file_path.split("/")
            if len(parts) >= MIN_PATH_PARTS_FOR_VERSION:
                model_type_found = parts[1]
                version = parts[2]
                key = f"{model_type_found}/{version}"
                if key not in models:
                    # Load metadata
                    try:
                        metadata = s3_client.download_json(file_path)
                        models[key] = metadata
                    except Exception as e:
                        logger.warning(f"Failed to load metadata from {file_path}: {e}")
    
    return list(models.values())


def get_latest_registered_model(s3_client: S3Client, registry_prefix: str,
                               model_type: str, deployed_only: bool = False) -> Optional[Dict]:
    """Get the latest registered model of a given type"""
    models = list_registered_models(s3_client, registry_prefix, model_type)
    
    if not models:
        return None
    
    # Filter by deployment status if needed
    if deployed_only:
        models = [m for m in models if m.get("deployed", False)]
    
    if not models:
        return None
    
    # Sort by registered_at (most recent first)
    models.sort(key=lambda x: x.get("registered_at", ""), reverse=True)
    return models[0]


def get_latest_production_model(s3_client: S3Client, registry_prefix: str,
                               model_type: str) -> Optional[Dict]:
    """
    Get the latest production model (tagged with "production")
    
    This is the recommended way to get the model currently in production.
    Uses tags instead of deployed flag for better separation of concerns.
    """
    models = list_registered_models(s3_client, registry_prefix, model_type)
    
    if not models:
        return None
    
    # Filter by production tag
    production_models = [
        m for m in models 
        if isinstance(m.get("tags"), list) and "production" in m.get("tags", [])
    ]
    
    if not production_models:
        return None
    
    # Sort by registered_at (most recent first)
    production_models.sort(key=lambda x: x.get("registered_at", ""), reverse=True)
    return production_models[0]


def promote_model_to_deploy(s3_client: S3Client, registry_prefix: str,
                            model_type: str, version: str) -> bool:
    """
    Promote a model version to production by adding "production" tag
    
    This separates training from production deployment.
    The model is tagged with ["production"] instead of just setting deployed=True.
    """
    # Find the model
    registry_path = f"{registry_prefix}/{model_type}/{version}"
    metadata_path = f"{registry_path}/metadata.json"
    
    if not s3_client.exists(metadata_path):
        logger.error(f"Model not found: {metadata_path}")
        return False
    
    # Load and update metadata
    metadata = s3_client.download_json(metadata_path)
    
    # Initialize tags if not present
    if "tags" not in metadata:
        metadata["tags"] = []
    
    # Add production tag if not already present
    if "production" not in metadata["tags"]:
        metadata["tags"].append("production")
        logger.info(f"Added 'production' tag to {model_type}/{version}")
    
    # Keep backward compatibility
    metadata["deployed"] = True
    metadata["deployed_at"] = datetime.now().isoformat()
    
    # Save updated metadata
    success = s3_client.upload_json(metadata, metadata_path)
    
    if success:
        logger.info(f"Model {model_type}/{version} promoted to production")
        logger.info(f"Tags: {metadata['tags']}")
    
    return success

