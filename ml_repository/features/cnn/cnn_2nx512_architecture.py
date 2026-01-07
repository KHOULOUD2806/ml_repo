"""
CNN 2xNx512 architecture
"""
import torch
import torch.nn as nn
from utils.statics import MAX_IMAGES, CLIP_DIM, STANDARD_FEATURE_DIM


class PairClassifier2Nx512(nn.Module):
    """CNN that processes 2xNx512 tensor directly with 2D convolutions"""
    def __init__(self, metadata_dim=STANDARD_FEATURE_DIM, max_images=MAX_IMAGES, clip_dim=CLIP_DIM, num_classes=3):
        super().__init__()
        self.max_images = max_images
        self.clip_dim = clip_dim
        self.clip_cnn = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.Dropout2d(0.2),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.Dropout2d(0.2),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(128, 256, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(256), nn.ReLU(), nn.Dropout2d(0.2),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU()
        )
        combined_dim = 256 + 32 + 1
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, clip_embeddings, metadata, similarity):
        """clip_embeddings: (batch, 2, N, 512), metadata: (batch, metadata_dim), similarity: (batch,)"""
        clip_features = self.clip_cnn(clip_embeddings)  # (batch, 256, 1, 1)
        clip_features = clip_features.view(clip_features.size(0), -1)  # (batch, 256)
        metadata_features = self.metadata_encoder(metadata)  # (batch, 32)
        combined = torch.cat([clip_features, metadata_features, similarity.unsqueeze(1)], dim=1)
        return self.classifier(combined)

