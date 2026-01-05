"""
CNN model implementation
"""
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from models.base import BaseModel
from models.cnn.helpers import create_cnn_model, create_cnn_dataloader
from models.cnn.training import train_cnn_epoch, predict_cnn_batch
from evaluation.metrics import calculate_metrics
from utils.logging_utils import setup_logger

logger = setup_logger("cnn_model", level="INFO")


class CNNModel(BaseModel):
    """CNN model for pair classification"""
    
    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.optimizer = None
        self.criterion = nn.CrossEntropyLoss()
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """Train CNN model"""
        embeddings_a_train, embeddings_b_train = X_train
        self.model = create_cnn_model(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        train_loader = create_cnn_dataloader(embeddings_a_train, embeddings_b_train, y_train)
        epochs = kwargs.get('epochs', 50)
        for epoch in range(epochs):
            loss = train_cnn_epoch(self.model, train_loader, self.criterion, self.optimizer, self.device)
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")
    
    def predict(self, X):
        """Make predictions"""
        embeddings_a, embeddings_b = X
        loader = create_cnn_dataloader(embeddings_a, embeddings_b, np.zeros(len(embeddings_a)), shuffle=False)
        return predict_cnn_batch(self.model, loader, self.device, return_proba=False)
    
    def predict_proba(self, X):
        """Predict probabilities"""
        embeddings_a, embeddings_b = X
        loader = create_cnn_dataloader(embeddings_a, embeddings_b, np.zeros(len(embeddings_a)), shuffle=False)
        return predict_cnn_batch(self.model, loader, self.device, return_proba=True)
    
    def get_metrics(self, X_test, y_test) -> Dict:
        """Calculate metrics"""
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        return calculate_metrics(y_test, y_pred, y_proba)
    
    @property
    def model_name(self) -> str:
        return "CNN"

