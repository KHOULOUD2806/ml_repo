"""
Model training - orchestrator and trainer classes
"""
from .trainer import train_models, ModelTrainingOrchestrator
from .trainers import (
    BaseModelTrainer,
    CatBoostTrainer,
    XGBoostTrainer,
    CNNTrainer,
    CNN2Nx512Trainer,
    # Legacy function wrappers
    train_catboost_model,
    train_xgboost_model,
    train_cnn_model,
    train_cnn_2nx512_model
)

__all__ = [
    'train_models',
    'ModelTrainingOrchestrator',
    'BaseModelTrainer',
    'CatBoostTrainer',
    'XGBoostTrainer',
    'CNNTrainer',
    'CNN2Nx512Trainer',
    # Legacy
    'train_catboost_model',
    'train_xgboost_model',
    'train_cnn_model',
    'train_cnn_2nx512_model',
]

