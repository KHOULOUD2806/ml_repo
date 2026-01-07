"""
CNN encoder for extracting features from CLIP embeddings
"""
import torch
import torch.nn as nn
from utils.statics import CLIP_DIM, CNN_FEATURE_DIM


class CNNFeatureExtractor(nn.Module):
    """CNN that extracts rich features from CLIP embeddings"""
    def __init__(self, clip_dim=CLIP_DIM, num_filters=256, num_layers=4):
        super().__init__()
        layers = []
        in_channels = clip_dim
        for i in range(num_layers):
            layers.extend([
                nn.Conv1d(in_channels, num_filters, kernel_size=3, padding=1),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            in_channels = num_filters
        self.conv_layers = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.feature_extractor = nn.Sequential(
            nn.Linear(num_filters, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, CNN_FEATURE_DIM)
        )
    
    def forward(self, images):
        """images: (B, N, CLIP_DIM) -> features: (B, CNN_FEATURE_DIM)"""
        B, N, clip_dim = images.shape
        x = images.transpose(1, 2)  # (B, 512, N)
        x = self.conv_layers(x)  # (B, num_filters, N)
        x = self.global_pool(x)  # (B, num_filters, 1)
        x = x.squeeze(-1)  # (B, num_filters)
        return self.feature_extractor(x)  # (B, 128)

