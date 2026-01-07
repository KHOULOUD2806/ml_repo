"""
Factory for creating appropriate model loader
"""
from typing import Optional
from models.io.base_loader import BaseModelLoader
from models.io.loaders import CatBoostModelLoader, XGBoostModelLoader, PyTorchModelLoader
from utils.s3_utils import S3Client
from utils.statics import (
    MODEL_TYPE_CATBOOST, MODEL_TYPE_CATBOOST_CNN,
    MODEL_TYPE_XGBOOST, MODEL_TYPE_CNN, MODEL_TYPE_CNN_2NX512
)


class ModelLoaderFactory:
    """Factory for creating appropriate model loader"""
    
    @staticmethod
    def create_loader(model_type: str, s3_client: S3Client, run_path: str, 
                     device: Optional[str] = None) -> BaseModelLoader:
        """Create appropriate loader based on model type"""
        if model_type in [MODEL_TYPE_CATBOOST, MODEL_TYPE_CATBOOST_CNN]:
            return CatBoostModelLoader(s3_client, run_path, device)
        elif model_type == MODEL_TYPE_XGBOOST:
            return XGBoostModelLoader(s3_client, run_path, device)
        elif model_type in [MODEL_TYPE_CNN, MODEL_TYPE_CNN_2NX512]:
            return PyTorchModelLoader(s3_client, run_path, device)
        else:
            # Default to CatBoost loader
            return CatBoostModelLoader(s3_client, run_path, device)

