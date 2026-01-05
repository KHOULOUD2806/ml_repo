"""
Model saving utilities - all model saving logic together
"""
from typing import Union
import pickle
import torch
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from utils.s3_utils import S3Client
from utils.statics import S3_PATH_MODELS


def save_model_to_s3(model: Union[CatBoostClassifier, XGBClassifier, torch.nn.Module],
                    model_type: str, s3_client: S3Client, run_path: str) -> bool:
    """Save model to S3 based on type"""
    model_path = f"{run_path}/{S3_PATH_MODELS}/{model_type}.pkl"
    if isinstance(model, (CatBoostClassifier, XGBClassifier)):
        buffer = pickle.dumps(model)
        return s3_client.client.put_object(
            Bucket=s3_client.bucket, Key=model_path,
            Body=buffer, ContentType='application/octet-stream'
        )
    elif isinstance(model, torch.nn.Module):
        buffer = pickle.dumps(model.state_dict())
        return s3_client.client.put_object(
            Bucket=s3_client.bucket, Key=model_path,
            Body=buffer, ContentType='application/octet-stream'
        )
    return False

