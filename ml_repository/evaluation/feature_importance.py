"""
Feature importance extraction with abstract base class
"""
from typing import Dict, List
from abc import ABC, abstractmethod
import numpy as np
from utils.statics import FEATURE_NAMES


class BaseFeatureImportanceExtractor(ABC):
    """Abstract base class for feature importance extraction"""
    
    @abstractmethod
    def extract(self, model, feature_names: List[str]) -> Dict[str, float]:
        """Extract feature importance from model"""
        pass


class CatBoostImportanceExtractor(BaseFeatureImportanceExtractor):
    """Extract feature importance from CatBoost model"""
    
    def extract(self, model, feature_names: List[str]) -> Dict[str, float]:
        """Extract CatBoost feature importance"""
        if hasattr(model, 'get_feature_importance'):
            importance = model.get_feature_importance()
            return dict(zip(feature_names, importance.tolist()))
        return {}


class XGBoostImportanceExtractor(BaseFeatureImportanceExtractor):
    """Extract feature importance from XGBoost model"""
    
    def extract(self, model, feature_names: List[str]) -> Dict[str, float]:
        """Extract XGBoost feature importance"""
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            return dict(zip(feature_names, importance.tolist()))
        return {}


def get_standard_feature_names() -> List[str]:
    """Get standard feature names"""
    return FEATURE_NAMES.copy()


def get_feature_importance(
    model,
    feature_names: List[str],
    model_type: str = "catboost"
) -> Dict[str, float]:
    """Extract feature importance from model using appropriate extractor"""
    if model_type == "catboost":
        extractor = CatBoostImportanceExtractor()
    elif model_type == "xgboost":
        extractor = XGBoostImportanceExtractor()
    else:
        return {}
    
    return extractor.extract(model, feature_names)


def get_combined_feature_importance(
    catboost_model,
    xgboost_model,
    feature_names: List[str]
) -> Dict[str, float]:
    """Get combined feature importance from CatBoost and XGBoost"""
    catboost_extractor = CatBoostImportanceExtractor()
    xgboost_extractor = XGBoostImportanceExtractor()
    
    catboost_imp = catboost_extractor.extract(catboost_model, feature_names)
    xgboost_imp = xgboost_extractor.extract(xgboost_model, feature_names)
    
    combined = {}
    for name in feature_names:
        cat_val = catboost_imp.get(name, 0)
        xgb_val = xgboost_imp.get(name, 0)
        combined[name] = (cat_val + xgb_val) / 2.0
    
    return combined
