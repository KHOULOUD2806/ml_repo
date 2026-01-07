"""
Model loading utilities - all model loading logic together (for inference)
Uses abstract base classes for organization
"""
from typing import Union, Optional
import torch
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from utils.s3_utils import S3Client
from models.io.factory import ModelLoaderFactory


def load_model_from_s3(model_type: str, s3_client: S3Client, run_path: str,
                      device: Optional[str] = None) -> Optional[Union[CatBoostClassifier, XGBClassifier, torch.nn.Module]]:
    """Load model from S3 based on type using factory pattern"""
    loader = ModelLoaderFactory.create_loader(model_type, s3_client, run_path, device)
    return loader.load(model_type)

