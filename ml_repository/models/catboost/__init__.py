"""
CatBoost models module
"""
from models.catboost.catboost_model import CatBoostModel
from models.catboost.catboost_with_cnn_features import CatBoostWithCNNFeatures

__all__ = ['CatBoostModel', 'CatBoostWithCNNFeatures']

