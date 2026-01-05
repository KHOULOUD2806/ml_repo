"""
Model Registry - Main registry class
"""
from typing import Dict, Optional, List
from datetime import datetime
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from models.registry.versioning import get_next_version
from models.registry.storage import copy_model_file

logger = setup_logger("model_registry", level="INFO")


class ModelRegistry:
    """Manages model registration in S3 registry"""
    
    def __init__(self, s3_client: S3Client, registry_prefix: str = "registry"):
        self.s3_client = s3_client
        self.registry_prefix = registry_prefix
    
    def register_model(self, model_type: str, model_path: str, metrics: Dict,
                      run_id: str, version: Optional[str] = None,
                      deploy: bool = False, config_path: Optional[str] = None) -> str:
        """
        Register a model in the registry
        
        Args:
            model_type: Type of model (e.g., 'voting-ensemble', 'catboost', 'xgboost')
            model_path: S3 path to the model file (from run). For ensemble, can be config_path
            metrics: Model metrics dictionary
            run_id: Training run ID
            version: Optional version string (e.g., 'v1', 'v2-deploy'). If None, auto-increments
            deploy: If True, creates a 'v<version>-deploy' version
            config_path: Optional path to config file (for ensemble models)
        
        Returns:
            Registry path where model was registered
        """
        from utils.statics import FIRST_VERSION_NUMBER
        
        # Generate version if not provided
        if version is None:
            version = get_next_version(self.s3_client, self.registry_prefix, model_type, deploy)
        
        # Create registry path: registry/<model_type>/v<version>-<date>/
        date_str = datetime.now().strftime("%Y%m%d")
        if deploy:
            registry_version = f"v{version}-deploy"
        else:
            registry_version = f"v{version}-{date_str}"
        
        registry_path = f"{self.registry_prefix}/{model_type}/{registry_version}"
        
        logger.info(f"Registering {model_type} model to {registry_path}")
        
        # Handle ensemble models (no .pkl file, just config)
        if model_type == "voting-ensemble" and config_path:
            registry_model_path = f"{registry_path}/ensemble_config.json"
            if not copy_model_file(self.s3_client, config_path, registry_model_path):
                raise RuntimeError(f"Failed to copy ensemble config from {config_path} to {registry_model_path}")
        else:
            # Copy model from run to registry
            model_filename = model_path.split("/")[-1]
            registry_model_path = f"{registry_path}/model.{model_filename.split('.')[-1]}"
            
            # Copy model file
            if not copy_model_file(self.s3_client, model_path, registry_model_path):
                raise RuntimeError(f"Failed to copy model from {model_path} to {registry_model_path}")
        
        # Save metrics and metadata (with Git commit hash)
        from models.registry.metadata import save_metrics, save_metadata
        from pathlib import Path
        repo_path = Path(__file__).parent.parent.parent.parent
        save_metrics(self.s3_client, registry_path, metrics, model_type, registry_version, run_id, deploy, repo_path)
        save_metadata(self.s3_client, registry_path, registry_model_path, model_type, registry_version, run_id, deploy, repo_path)
        
        logger.info(f"Model registered successfully: {registry_path}")
        return registry_path
    
    def list_models(self, model_type: Optional[str] = None) -> List[Dict]:
        """List all registered models"""
        from models.registry.queries import list_registered_models
        return list_registered_models(self.s3_client, self.registry_prefix, model_type)
    
    def get_latest_model(self, model_type: str, deployed_only: bool = False) -> Optional[Dict]:
        """Get the latest registered model of a given type"""
        from models.registry.queries import get_latest_registered_model
        return get_latest_registered_model(self.s3_client, self.registry_prefix, model_type, deployed_only)
    
    def get_latest_production_model(self, model_type: str) -> Optional[Dict]:
        """Get the latest production model (convenience method)"""
        from models.registry.queries import get_latest_production_model
        return get_latest_production_model(self.s3_client, self.registry_prefix, model_type)
    
    def promote_to_deploy(self, model_type: str, version: str) -> bool:
        """Promote a model version to deployment"""
        from models.registry.queries import promote_model_to_deploy
        return promote_model_to_deploy(self.s3_client, self.registry_prefix, model_type, version)

