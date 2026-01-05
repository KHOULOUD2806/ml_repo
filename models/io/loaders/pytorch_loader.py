"""
PyTorch model loader
"""
import pickle
from typing import Optional
import torch
from models.io.base_loader import BaseModelLoader
from utils.s3_utils import S3Client


class PyTorchModelLoader(BaseModelLoader):
    """Load PyTorch models from S3"""
    
    def load(self, model_type: str) -> Optional[torch.nn.Module]:
        """Load PyTorch model state dict"""
        model_path = self._get_model_path(model_type)
        
        if not self._model_exists(model_path):
            return None
        
        try:
            response = self.s3_client.client.get_object(
                Bucket=self.s3_client.bucket, Key=model_path
            )
            buffer = response['Body'].read()
            state_dict = pickle.loads(buffer)
            # Note: Model architecture must be recreated before loading state_dict
            # This should be handled by the specific model class
            return state_dict
        except Exception as e:
            print(f"Error loading PyTorch model from {model_path}: {e}")
            return None

