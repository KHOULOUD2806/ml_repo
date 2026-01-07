"""
CatBoost model implementation
"""
from typing import Dict, Optional
from collections import Counter
from catboost import Pool
from models.base import BaseModel
from models.catboost.catboost_config import create_catboost_model
from models.catboost.class_weights import calculate_class_weights
from evaluation.metrics import calculate_metrics
from utils.logging_utils import setup_logger

logger = setup_logger("catboost_model", level="INFO")


class CatBoostModel(BaseModel):
    """CatBoost model with best hyperparameters"""
    
    def __init__(self, label_counts_all: Optional[Counter] = None):
        self.model = None
        self.class_weights = calculate_class_weights(label_counts_all) if label_counts_all else {}
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """Train CatBoost model"""
        self.model = create_catboost_model(self.class_weights)
        train_pool = Pool(X_train, y_train)
        if X_val is not None and y_val is not None:
            self.model.fit(train_pool, eval_set=Pool(X_val, y_val), plot=False)
        else:
            self.model.fit(train_pool, plot=False)
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)
    
    def get_metrics(self, X_test, y_test) -> Dict:
        return calculate_metrics(y_test, self.predict(X_test), self.predict_proba(X_test))
    
    @property
    def model_name(self) -> str:
        return "CatBoost"

