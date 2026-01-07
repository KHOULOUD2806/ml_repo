"""
CNN 2xNx512 model implementation
"""
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from models.base import BaseModel
from models.cnn.helpers import create_cnn_2nx512_model, create_cnn_2nx512_dataloader
from models.cnn.training import train_2nx512_epoch, predict_2nx512_batch
from evaluation.metrics import calculate_metrics
from utils.logging_utils import setup_logger
from utils.statics import STANDARD_FEATURE_DIM, MAX_IMAGES

logger = setup_logger("cnn_2nx512_model", level="INFO")


class CNN2Nx512Model(BaseModel):
    """CNN model using 2xNx512 architecture"""
    
    def __init__(self, metadata_dim: int = None, max_images: int = None, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.metadata_dim = metadata_dim or STANDARD_FEATURE_DIM
        self.max_images = max_images or MAX_IMAGES
        self.model = None
        self.optimizer = None
        self.criterion = nn.CrossEntropyLoss()
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """Train CNN model"""
        clip_emb_train, metadata_train, sim_train = X_train
        self.model = create_cnn_2nx512_model(self.metadata_dim, self.max_images, self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)
        train_loader = create_cnn_2nx512_dataloader(clip_emb_train, metadata_train, sim_train, y_train)
        epochs = kwargs.get('epochs', 50)
        for epoch in range(epochs):
            loss = train_2nx512_epoch(self.model, train_loader, self.criterion, self.optimizer, self.device)
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")
    
    def predict(self, X):
        """Make predictions"""
        clip_emb, metadata, similarities = X
        loader = create_cnn_2nx512_dataloader(clip_emb, metadata, similarities, np.zeros(len(clip_emb)), shuffle=False)
        return predict_2nx512_batch(self.model, loader, self.device, return_proba=False)
    
    def predict_proba(self, X):
        """Predict probabilities"""
        clip_emb, metadata, similarities = X
        loader = create_cnn_2nx512_dataloader(clip_emb, metadata, similarities, np.zeros(len(clip_emb)), shuffle=False)
        return predict_2nx512_batch(self.model, loader, self.device, return_proba=True)
    
    def get_metrics(self, X_test, y_test) -> Dict:
        """Calculate metrics"""
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        return calculate_metrics(y_test, y_pred, y_proba)
    
    @property
    def model_name(self) -> str:
        return "CNN_2Nx512"

