"""
XGBoost model implementation
"""
from typing import Dict
from sklearn.utils.class_weight import compute_sample_weight
from models.base import BaseModel
from models.xgboost.xgboost_config import create_xgboost_model
from evaluation.metrics import calculate_metrics


class XGBoostModel(BaseModel):
    """XGBoost model with best hyperparameters"""
    
    def __init__(self):
        self.model = None
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """Train XGBoost model"""
        sample_weights = compute_sample_weight('balanced', y_train)
        self.model = create_xgboost_model()
        if X_val is not None and y_val is not None:
            self.model.fit(X_train, y_train, sample_weight=sample_weights,
                          eval_set=[(X_val, y_val)], verbose=False)
        else:
            self.model.fit(X_train, y_train, sample_weight=sample_weights, verbose=False)
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict probabilities"""
        return self.model.predict_proba(X)
    
    def get_metrics(self, X_test, y_test) -> Dict:
        """Calculate metrics"""
        y_pred = self.predict(X_test)
        return calculate_metrics(y_test, y_pred, self.predict_proba(X_test))
    
    @property
    def model_name(self) -> str:
        return "XGBoost"

