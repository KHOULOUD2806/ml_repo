"""
CatBoost model loader
"""
import pickle
from typing import Optional
from catboost import CatBoostClassifier
from models.io.base_loader import BaseModelLoader
from utils.s3_utils import S3Client


class CatBoostModelLoader(BaseModelLoader):
    """Load CatBoost models from S3"""
    
    def load(self, model_type: str) -> Optional[CatBoostClassifier]:
        """Load CatBoost model"""
        model_path = self._get_model_path(model_type)
        
        if not self._model_exists(model_path):
            return None
        
        try:
            response = self.s3_client.client.get_object(
                Bucket=self.s3_client.bucket, Key=model_path
            )
            buffer = response['Body'].read()
            return pickle.loads(buffer)
        except Exception as e:
            print(f"Error loading CatBoost model from {model_path}: {e}")
            return None

