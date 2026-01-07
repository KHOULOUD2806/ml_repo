"""
Voting ensemble model - combines multiple models for better predictions
"""
from typing import Dict, List
import numpy as np
from models.base import BaseModel
from models.voting.optimizer import optimize_ensemble_weights
from evaluation.metrics import calculate_metrics
from utils.logging_utils import setup_logger

logger = setup_logger("voting_ensemble", level="INFO")


class VotingEnsembleModel(BaseModel):
    """Voting ensemble model that combines predictions from multiple models"""
    
    def __init__(self, models: List[BaseModel]):
        self.models = models
        self.weights = None
        self.model = None  # Not used for ensemble
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """Fit ensemble by optimizing weights"""
        if X_val is not None and y_val is not None:
            self.weights = optimize_ensemble_weights(self.models, X_val, y_val)
        else:
            self.weights = [1.0 / len(self.models)] * len(self.models)
        logger.info(f"Ensemble weights: {self.weights}")
    
    def predict(self, X):
        """Make ensemble predictions"""
        probas = [model.predict_proba(X) for model in self.models]
        ensemble_proba = sum(w * p for w, p in zip(self.weights, probas))
        return np.argmax(ensemble_proba, axis=1)
    
    def predict_proba(self, X):
        """Predict ensemble probabilities"""
        probas = [model.predict_proba(X) for model in self.models]
        return sum(w * p for w, p in zip(self.weights, probas))
    
    def get_metrics(self, X_test, y_test) -> Dict:
        """Calculate metrics"""
        ensemble_proba = self.predict_proba(X_test)
        y_pred = np.argmax(ensemble_proba, axis=1)
        metrics = calculate_metrics(y_test, y_pred, ensemble_proba)
        return metrics
    
    @property
    def model_name(self) -> str:
        return "VotingEnsemble"

