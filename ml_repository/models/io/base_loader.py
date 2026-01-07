"""
Abstract base class for model loading
"""
from abc import ABC, abstractmethod
from typing import Optional, Union
import torch
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from utils.s3_utils import S3Client


class BaseModelLoader(ABC):
    """Abstract base class for model loading from S3"""
    
    def __init__(self, s3_client: S3Client, run_path: str, device: Optional[str] = None):
        self.s3_client = s3_client
        self.run_path = run_path
        self.device = device
    
    @abstractmethod
    def load(self, model_type: str) -> Optional[Union[CatBoostClassifier, XGBClassifier, torch.nn.Module]]:
        """Load model from S3"""
        pass
    
    def _get_model_path(self, model_type: str) -> str:
        """Get S3 path for model"""
        from utils.statics import S3_PATH_MODELS
        return f"{self.run_path}/{S3_PATH_MODELS}/{model_type}.pkl"
    
    def _model_exists(self, model_path: str) -> bool:
        """Check if model exists in S3"""
        return self.s3_client.exists(model_path)
