"""
CatBoost model trained on combined CNN + standard features
"""
from typing import Dict
from catboost import CatBoostClassifier, Pool
from models.base import BaseModel
from models.catboost.catboost_config import get_catboost_params
from models.catboost.class_weights import calculate_class_weights
from evaluation.metrics import calculate_metrics
from collections import Counter
from utils.logging_utils import setup_logger

logger = setup_logger("catboost_cnn", level="INFO")


class CatBoostWithCNNFeatures(BaseModel):
    """CatBoost trained on CNN features + standard features"""
    
    def __init__(self, label_counts: Counter):
        self.label_counts = label_counts
        self.model = None
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """Train CatBoost on combined features"""
        class_weights = calculate_class_weights(self.label_counts)
        logger.info(f"Class weights: {class_weights}")
        params = get_catboost_params()
        params['class_weights'] = class_weights
        self.model = CatBoostClassifier(**params)
        train_pool = Pool(X_train, y_train)
        if X_val is not None and y_val is not None:
            self.model.fit(train_pool, eval_set=Pool(X_val, y_val), verbose=100)
        else:
            self.model.fit(train_pool, verbose=100)
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict probabilities"""
        return self.model.predict_proba(X)
    
    def get_metrics(self, X_test, y_test) -> Dict:
        """Calculate metrics"""
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        return calculate_metrics(y_test, y_pred, y_proba)
    
    @property
    def model_name(self) -> str:
        return "CatBoost_CNN_Features"

