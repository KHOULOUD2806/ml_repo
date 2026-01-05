"""
Base model interface - All models must implement this interface
"""
from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional
import numpy as np


class BaseModel(ABC):
    """Base class for all ML models - scikit-learn style interface"""
    
    @abstractmethod
    def fit(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """Train the model"""
        pass
    
    @abstractmethod
    def predict(self, X):
        """Make predictions"""
        pass
    
    @abstractmethod
    def predict_proba(self, X):
        """Predict class probabilities"""
        pass
    
    @abstractmethod
    def get_metrics(self, X_test, y_test) -> Dict:
        """Calculate and return metrics"""
        pass
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return model name"""
        pass

