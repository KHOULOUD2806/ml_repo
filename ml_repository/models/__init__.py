"""
Models package - all model-related code (training, inference, loading, saving)
"""
from models.base import BaseModel
from models.catboost.catboost_model import CatBoostModel
from models.xgboost.xgboost_model import XGBoostModel
from models.voting.voting_ensemble import VotingEnsembleModel
from models.cnn.cnn_model import CNNModel
from models.cnn.cnn_2nx512_model import CNN2Nx512Model
from models.catboost.catboost_with_cnn_features import CatBoostWithCNNFeatures
from models.io import save_model_to_s3, load_model_from_s3
from models.training import train_models
from models.registry import ModelRegistry

__all__ = [
    'BaseModel',
    'CatBoostModel',
    'XGBoostModel',
    'VotingEnsembleModel',
    'CNNModel',
    'CNN2Nx512Model',
    'CatBoostWithCNNFeatures',
    'save_model_to_s3',
    'load_model_from_s3',
    'train_models',
    'ModelRegistry',
]
